from __future__ import annotations

import argparse
import csv
import json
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
    parser = argparse.ArgumentParser(description="Run JEPA t+1 inference on test split.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/t1/test.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/jepa_t1/best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/jepa_t1/infer_test"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-batches", type=int, default=None)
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
        raise RuntimeError(f"No rows in split: {csv_path}")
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
    out = {"sample_file": batch["sample_file"]}
    for k, v in batch.items():
        if k == "sample_file":
            continue
        out[k] = v.to(device, non_blocking=True)
    return out


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    rows = load_rows(args.split_csv)
    dataset = JepaNpzDataset(args.data_dir, rows)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        collate_fn=collate_fn,
    )

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    latent_dim = int(ckpt_args.get("latent_dim", 256))
    use_modality_flags = bool(ckpt_args.get("use_modality_flags", False))
    ego_dim = int(dataset[0]["ego_hist"].shape[-1])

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

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = out_dir / "predictions_t1.csv"

    totals = {"mse": 0.0, "cos": 0.0, "count": 0}

    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_file",
                "mse_zhat_vs_target",
                "cos_zhat_vs_target",
            ],
        )
        writer.writeheader()

        with torch.no_grad():
            for bidx, batch in enumerate(loader):
                if args.max_batches is not None and bidx >= args.max_batches:
                    break
                batch = to_device(batch, device)
                modality_flags = None
                if use_modality_flags:
                    modality_flags = torch.zeros(
                        (int(batch["img_hist"].shape[0]), 3),
                        device=device,
                        dtype=batch["img_hist"].dtype,
                    )
                z_t = online_encoder(
                    batch["img_hist"],
                    batch["scan_hist"],
                    batch["scan_mask_hist"],
                    batch["ego_hist"],
                    modality_flags=modality_flags,
                )
                z_hat = predictor(z_t)
                z_t1_tar = target_encoder(
                    batch["img_t1"].unsqueeze(1),
                    batch["scan_t1"].unsqueeze(1),
                    batch["scan_mask_t1"].unsqueeze(1),
                    batch["ego_t1"].unsqueeze(1),
                    modality_flags=modality_flags,
                )

                mse_each = torch.mean((z_hat - z_t1_tar) ** 2, dim=1)
                cos_each = F.cosine_similarity(z_hat, z_t1_tar, dim=1)

                for i, sample_file in enumerate(batch["sample_file"]):
                    mse_val = float(mse_each[i].item())
                    cos_val = float(cos_each[i].item())
                    writer.writerow(
                        {
                            "sample_file": sample_file,
                            "mse_zhat_vs_target": mse_val,
                            "cos_zhat_vs_target": cos_val,
                        }
                    )
                    totals["mse"] += mse_val
                    totals["cos"] += cos_val
                    totals["count"] += 1

    if totals["count"] == 0:
        raise RuntimeError("No inference samples processed.")

    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "split_csv": str(args.split_csv.resolve()),
        "data_dir": str(args.data_dir.resolve()),
        "device": str(device),
        "count": int(totals["count"]),
        "mean_mse_zhat_vs_target": totals["mse"] / totals["count"],
        "mean_cos_zhat_vs_target": totals["cos"] / totals["count"],
        "predictions_csv": str(pred_csv.resolve()),
    }
    with (out_dir / "infer_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Inference finished.")
    print(f"  count={summary['count']}")
    print(f"  mean_mse={summary['mean_mse_zhat_vs_target']:.6f}")
    print(f"  mean_cos={summary['mean_cos_zhat_vs_target']:.6f}")
    print(f"  out_dir={out_dir}")


if __name__ == "__main__":
    main()
