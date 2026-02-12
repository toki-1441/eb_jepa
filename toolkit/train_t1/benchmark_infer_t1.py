from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from toolkit.train_t1.train_jepa_t1 import MultiModalEncoder, Predictor
except ImportError:
    from train_jepa_t1 import MultiModalEncoder, Predictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detailed JEPA t+1 inference benchmark (latency/throughput)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/t1/test.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/jepa_t1/best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/jepa_t1/benchmark_infer"))
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="1,2,4,8,16,32",
        help="Comma-separated batch sizes to benchmark.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--warmup-batches", type=int, default=5)
    parser.add_argument("--timed-batches", type=int, default=30)
    parser.add_argument(
        "--model-only-iters",
        type=int,
        default=120,
        help="Iterations for model-only microbenchmark.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def choose_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader]
    if not rows:
        raise RuntimeError(f"No rows in split CSV: {csv_path}")
    return rows


class JepaNpzDataset(Dataset):
    def __init__(self, data_dir: Path, rows: list[dict[str, str]]) -> None:
        self.data_dir = data_dir
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        sample_file = row["sample_file"]
        sample_path = self.data_dir / sample_file
        with np.load(sample_path) as npz:
            item = {
                "sample_file": sample_file,
                "img_hist": torch.from_numpy(npz["img_hist"].astype(np.float32)),
                "scan_hist": torch.from_numpy(npz["scan_hist"].astype(np.float32)),
                "scan_mask_hist": torch.from_numpy(npz["scan_mask_hist"].astype(np.float32)),
                "ego_hist": torch.from_numpy(npz["ego_hist"].astype(np.float32)),
                "img_t1": torch.from_numpy(npz["img_t1"].astype(np.float32)),
                "scan_t1": torch.from_numpy(npz["scan_t1"].astype(np.float32)),
                "scan_mask_t1": torch.from_numpy(npz["scan_mask_t1"].astype(np.float32)),
                "ego_t1": torch.from_numpy(npz["ego_t1"].astype(np.float32)),
            }
        return item


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    keys_tensor = [
        "img_hist",
        "scan_hist",
        "scan_mask_hist",
        "ego_hist",
        "img_t1",
        "scan_t1",
        "scan_mask_t1",
        "ego_t1",
    ]
    out: dict[str, Any] = {}
    out["sample_file"] = [x["sample_file"] for x in batch]
    for k in keys_tensor:
        out[k] = torch.stack([x[k] for x in batch], dim=0)
    return out


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"sample_file": batch["sample_file"]}
    for k, v in batch.items():
        if k == "sample_file":
            continue
        out[k] = v.to(device, non_blocking=True)
    return out


def maybe_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def stats_ms(values_sec: list[float]) -> dict[str, float]:
    if not values_sec:
        return {
            "count": 0,
            "mean_ms": float("nan"),
            "std_ms": float("nan"),
            "p50_ms": float("nan"),
            "p90_ms": float("nan"),
            "p95_ms": float("nan"),
            "p99_ms": float("nan"),
            "min_ms": float("nan"),
            "max_ms": float("nan"),
        }
    arr = np.asarray(values_sec, dtype=np.float64) * 1000.0
    return {
        "count": int(arr.size),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


@dataclass
class Models:
    online_encoder: MultiModalEncoder
    target_encoder: MultiModalEncoder
    predictor: Predictor


def load_models(
    checkpoint: Path, device: torch.device, ego_dim: int
) -> tuple[Models, int, bool]:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    latent_dim = int(ckpt_args.get("latent_dim", 256))
    use_modality_flags = bool(ckpt_args.get("use_modality_flags", False))

    online_encoder = MultiModalEncoder(
        ego_dim=ego_dim,
        latent_dim=latent_dim,
        use_modality_flags=use_modality_flags,
    ).to(device)
    target_encoder = MultiModalEncoder(
        ego_dim=ego_dim,
        latent_dim=latent_dim,
        use_modality_flags=use_modality_flags,
    ).to(device)
    predictor = Predictor(latent_dim=latent_dim).to(device)
    online_encoder.load_state_dict(ckpt["online_encoder"])
    target_encoder.load_state_dict(ckpt["target_encoder"])
    predictor.load_state_dict(ckpt["predictor"])
    online_encoder.eval()
    target_encoder.eval()
    predictor.eval()
    return (
        Models(online_encoder=online_encoder, target_encoder=target_encoder, predictor=predictor),
        latent_dim,
        use_modality_flags,
    )


def run_end_to_end_benchmark(
    models: Models,
    loader: DataLoader,
    device: torch.device,
    use_modality_flags: bool,
    warmup_batches: int,
    timed_batches: int,
) -> dict[str, Any]:
    fetch_times: list[float] = []
    h2d_times: list[float] = []
    forward_times: list[float] = []
    post_times: list[float] = []
    total_step_times: list[float] = []
    samples_per_step: list[int] = []

    total_batches = len(loader)
    if total_batches <= 0:
        return {
            "timed_steps": 0,
            "total_samples": 0,
            "throughput_samples_per_sec": float("nan"),
            "warmup_steps_requested": int(warmup_batches),
            "warmup_steps_used": 0,
            "timed_steps_requested": int(timed_batches),
            "timed_steps_used": 0,
            "fetch": stats_ms(fetch_times),
            "host_to_device": stats_ms(h2d_times),
            "forward": stats_ms(forward_times),
            "post": stats_ms(post_times),
            "step_total": stats_ms(total_step_times),
        }

    warmup_used = min(max(0, warmup_batches), max(0, total_batches - 1))
    timed_used = min(max(1, timed_batches), max(1, total_batches - warmup_used))

    it = iter(loader)
    needed = warmup_used + timed_used
    timed_done = 0

    with torch.no_grad():
        for step_idx in range(needed):
            t_fetch0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            t_fetch1 = time.perf_counter()

            maybe_sync(device)
            t_h2d0 = time.perf_counter()
            batch = to_device(batch, device)
            maybe_sync(device)
            t_h2d1 = time.perf_counter()

            maybe_sync(device)
            t_fwd0 = time.perf_counter()
            modality_flags = None
            if use_modality_flags:
                modality_flags = torch.zeros(
                    (int(batch["img_hist"].shape[0]), 3),
                    device=device,
                    dtype=batch["img_hist"].dtype,
                )
            z_t = models.online_encoder(
                batch["img_hist"],
                batch["scan_hist"],
                batch["scan_mask_hist"],
                batch["ego_hist"],
                modality_flags=modality_flags,
            )
            z_hat = models.predictor(z_t)
            z_t1_tar = models.target_encoder(
                batch["img_t1"].unsqueeze(1),
                batch["scan_t1"].unsqueeze(1),
                batch["scan_mask_t1"].unsqueeze(1),
                batch["ego_t1"].unsqueeze(1),
                modality_flags=modality_flags,
            )
            maybe_sync(device)
            t_fwd1 = time.perf_counter()

            maybe_sync(device)
            t_post0 = time.perf_counter()
            mse_each = torch.mean((z_hat - z_t1_tar) ** 2, dim=1)
            cos_each = F.cosine_similarity(z_hat, z_t1_tar, dim=1)
            _ = float(mse_each.mean().item() + cos_each.mean().item())
            maybe_sync(device)
            t_post1 = time.perf_counter()

            if step_idx >= warmup_used:
                fetch = t_fetch1 - t_fetch0
                h2d = t_h2d1 - t_h2d0
                fwd = t_fwd1 - t_fwd0
                post = t_post1 - t_post0
                total = fetch + h2d + fwd + post
                fetch_times.append(fetch)
                h2d_times.append(h2d)
                forward_times.append(fwd)
                post_times.append(post)
                total_step_times.append(total)
                samples_per_step.append(int(batch["img_hist"].shape[0]))
                timed_done += 1
                if timed_done >= timed_used:
                    break

    total_samples = int(sum(samples_per_step))
    total_time = float(sum(total_step_times))
    throughput = (total_samples / total_time) if total_time > 0 else float("nan")
    return {
        "timed_steps": len(total_step_times),
        "total_samples": total_samples,
        "throughput_samples_per_sec": throughput,
        "warmup_steps_requested": int(warmup_batches),
        "warmup_steps_used": int(warmup_used),
        "timed_steps_requested": int(timed_batches),
        "timed_steps_used": int(timed_used),
        "fetch": stats_ms(fetch_times),
        "host_to_device": stats_ms(h2d_times),
        "forward": stats_ms(forward_times),
        "post": stats_ms(post_times),
        "step_total": stats_ms(total_step_times),
    }


def run_model_only_benchmark(
    models: Models,
    batch_dev: dict[str, Any],
    device: torch.device,
    use_modality_flags: bool,
    iters: int,
) -> dict[str, Any]:
    enc_times: list[float] = []
    pred_times: list[float] = []
    target_times: list[float] = []
    post_times: list[float] = []
    total_times: list[float] = []

    # warmup
    with torch.no_grad():
        for _ in range(10):
            modality_flags = None
            if use_modality_flags:
                modality_flags = torch.zeros(
                    (int(batch_dev["img_hist"].shape[0]), 3),
                    device=device,
                    dtype=batch_dev["img_hist"].dtype,
                )
            _ = models.predictor(
                models.online_encoder(
                    batch_dev["img_hist"],
                    batch_dev["scan_hist"],
                    batch_dev["scan_mask_hist"],
                    batch_dev["ego_hist"],
                    modality_flags=modality_flags,
                )
            )
            maybe_sync(device)

    with torch.no_grad():
        for _ in range(iters):
            maybe_sync(device)
            t0 = time.perf_counter()
            modality_flags = None
            if use_modality_flags:
                modality_flags = torch.zeros(
                    (int(batch_dev["img_hist"].shape[0]), 3),
                    device=device,
                    dtype=batch_dev["img_hist"].dtype,
                )
            z_t = models.online_encoder(
                batch_dev["img_hist"],
                batch_dev["scan_hist"],
                batch_dev["scan_mask_hist"],
                batch_dev["ego_hist"],
                modality_flags=modality_flags,
            )
            maybe_sync(device)
            t1 = time.perf_counter()
            z_hat = models.predictor(z_t)
            maybe_sync(device)
            t2 = time.perf_counter()
            z_t1_tar = models.target_encoder(
                batch_dev["img_t1"].unsqueeze(1),
                batch_dev["scan_t1"].unsqueeze(1),
                batch_dev["scan_mask_t1"].unsqueeze(1),
                batch_dev["ego_t1"].unsqueeze(1),
                modality_flags=modality_flags,
            )
            maybe_sync(device)
            t3 = time.perf_counter()
            mse_each = torch.mean((z_hat - z_t1_tar) ** 2, dim=1)
            cos_each = F.cosine_similarity(z_hat, z_t1_tar, dim=1)
            _ = float(mse_each.mean().item() + cos_each.mean().item())
            maybe_sync(device)
            t4 = time.perf_counter()

            enc_times.append(t1 - t0)
            pred_times.append(t2 - t1)
            target_times.append(t3 - t2)
            post_times.append(t4 - t3)
            total_times.append(t4 - t0)

    bsz = int(batch_dev["img_hist"].shape[0])
    total_time = float(sum(total_times))
    throughput = (bsz * len(total_times) / total_time) if total_time > 0 else float("nan")
    return {
        "iters": len(total_times),
        "batch_size": bsz,
        "throughput_samples_per_sec": throughput,
        "online_encoder": stats_ms(enc_times),
        "predictor": stats_ms(pred_times),
        "target_encoder": stats_ms(target_times),
        "post": stats_ms(post_times),
        "total": stats_ms(total_times),
    }


def flatten_for_csv(result: dict[str, Any], batch_size: int) -> dict[str, Any]:
    row = {
        "batch_size": batch_size,
        "timed_steps": result["end_to_end"]["timed_steps"],
        "total_samples": result["end_to_end"]["total_samples"],
        "e2e_throughput_samples_per_sec": result["end_to_end"]["throughput_samples_per_sec"],
        "e2e_step_mean_ms": result["end_to_end"]["step_total"]["mean_ms"],
        "e2e_step_p95_ms": result["end_to_end"]["step_total"]["p95_ms"],
        "e2e_forward_mean_ms": result["end_to_end"]["forward"]["mean_ms"],
        "e2e_fetch_mean_ms": result["end_to_end"]["fetch"]["mean_ms"],
        "model_only_throughput_samples_per_sec": result["model_only"]["throughput_samples_per_sec"],
        "model_only_total_mean_ms": result["model_only"]["total"]["mean_ms"],
        "model_only_total_p95_ms": result["model_only"]["total"]["p95_ms"],
        "model_only_encoder_mean_ms": result["model_only"]["online_encoder"]["mean_ms"],
        "model_only_predictor_mean_ms": result["model_only"]["predictor"]["mean_ms"],
        "model_only_target_mean_ms": result["model_only"]["target_encoder"]["mean_ms"],
    }
    return row


def parse_batch_sizes(text: str) -> list[int]:
    values: list[int] = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if v <= 0:
            raise ValueError(f"Invalid batch size: {v}")
        values.append(v)
    if not values:
        raise ValueError("No valid batch sizes.")
    return values


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = choose_device(args.device)
    rows = load_rows(args.split_csv)
    dataset = JepaNpzDataset(args.data_dir, rows)
    batch_sizes = parse_batch_sizes(args.batch_sizes)

    ego_dim = int(dataset[0]["ego_hist"].shape[-1])
    models, latent_dim, use_modality_flags = load_models(
        args.checkpoint, device=device, ego_dim=ego_dim
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_json = args.out_dir / "benchmark_summary.json"
    results_csv = args.out_dir / "benchmark_table.csv"

    all_results: dict[str, Any] = {
        "environment": {
            "device": str(device),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
        },
        "config": {
            "data_dir": str(args.data_dir.resolve()),
            "split_csv": str(args.split_csv.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "dataset_size": len(dataset),
            "latent_dim": latent_dim,
            "use_modality_flags": use_modality_flags,
            "warmup_batches": int(args.warmup_batches),
            "timed_batches": int(args.timed_batches),
            "model_only_iters": int(args.model_only_iters),
            "num_workers": int(args.num_workers),
            "batch_sizes": batch_sizes,
        },
        "results": {},
    }

    csv_rows: list[dict[str, Any]] = []

    for bsz in batch_sizes:
        loader = DataLoader(
            dataset,
            batch_size=bsz,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=False,
            collate_fn=collate_fn,
            drop_last=False,
        )

        end_to_end = run_end_to_end_benchmark(
            models=models,
            loader=loader,
            device=device,
            use_modality_flags=use_modality_flags,
            warmup_batches=args.warmup_batches,
            timed_batches=args.timed_batches,
        )

        # build one resident batch for model-only microbenchmark
        first_batch = next(iter(loader))
        first_batch = to_device(first_batch, device)
        model_only = run_model_only_benchmark(
            models=models,
            batch_dev=first_batch,
            device=device,
            use_modality_flags=use_modality_flags,
            iters=args.model_only_iters,
        )

        result = {"end_to_end": end_to_end, "model_only": model_only}
        all_results["results"][str(bsz)] = result
        csv_rows.append(flatten_for_csv(result, batch_size=bsz))

        print(
            f"[bench] bs={bsz} "
            f"e2e_step_mean_ms={end_to_end['step_total']['mean_ms']:.3f} "
            f"e2e_step_p95_ms={end_to_end['step_total']['p95_ms']:.3f} "
            f"e2e_throughput={end_to_end['throughput_samples_per_sec']:.2f} samples/s "
            f"model_only_total_mean_ms={model_only['total']['mean_ms']:.3f}"
        )

    with results_json.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    if csv_rows:
        with results_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    print("Benchmark finished.")
    print(f"  results_json={results_json}")
    print(f"  results_csv={results_csv}")


if __name__ == "__main__":
    main()
