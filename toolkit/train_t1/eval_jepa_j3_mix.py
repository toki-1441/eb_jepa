from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from toolkit.train_t1.train_jepa_j3_mix import DeltaPredictor
    from toolkit.train_t1.train_jepa_t1 import MultiModalEncoder
except ImportError:
    from train_jepa_j3_mix import DeltaPredictor
    from train_jepa_t1 import MultiModalEncoder


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Stage J3 mixed-delta JEPA on test split.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dirs", type=str, default="data/extracted_j3_d3,data/extracted_j3_d5")
    parser.add_argument("--split-dirs", type=str, default="data/splits/j3_d3,data/splits/j3_d5")
    parser.add_argument("--deltas", type=str, default="3,5")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/jepa_j3_mix_d35/eval_test"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-qualitative", type=int, default=6)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def choose_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_csv_paths(text: str) -> list[Path]:
    items = [x.strip() for x in text.split(",") if x.strip()]
    if not items:
        raise ValueError("Path list is empty.")
    return [Path(x) for x in items]


def parse_int_list(text: str) -> list[int]:
    items = [x.strip() for x in text.split(",") if x.strip()]
    if not items:
        raise ValueError("Integer list is empty.")
    vals = [int(x) for x in items]
    if any(v <= 0 for v in vals):
        raise ValueError(f"All deltas must be positive: {vals}")
    return vals


@dataclass
class TestRef:
    data_dir: Path
    sample_file: str
    stamp_t_ns: int
    stamp_t1_ns: int
    delta: int


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing split csv: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows in {path}")
    return rows


def build_test_refs(data_dirs: list[Path], split_dirs: list[Path], deltas: list[int]) -> list[TestRef]:
    refs: list[TestRef] = []
    for data_dir, split_dir, delta in zip(data_dirs, split_dirs, deltas):
        rows = load_rows(split_dir / "test.csv")
        for row in rows:
            refs.append(
                TestRef(
                    data_dir=data_dir,
                    sample_file=row["sample_file"],
                    stamp_t_ns=int(row["stamp_t_ns"]),
                    stamp_t1_ns=int(row["stamp_t1_ns"]),
                    delta=int(delta),
                )
            )
    if not refs:
        raise RuntimeError("No mixed test refs.")
    return refs


class MixedTestDataset(Dataset):
    def __init__(self, refs: list[TestRef]) -> None:
        self.refs = refs

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ref = self.refs[idx]
        sample_path = ref.data_dir / ref.sample_file
        with np.load(sample_path) as npz:
            return {
                "sample_file": ref.sample_file,
                "stamp_t_ns": ref.stamp_t_ns,
                "stamp_t1_ns": ref.stamp_t1_ns,
                "delta": ref.delta,
                "img_hist": torch.from_numpy(npz["img_hist"].astype(np.float32)),
                "scan_hist": torch.from_numpy(npz["scan_hist"].astype(np.float32)),
                "scan_mask_hist": torch.from_numpy(npz["scan_mask_hist"].astype(np.float32)),
                "ego_hist": torch.from_numpy(npz["ego_hist"].astype(np.float32)),
                "img_t1": torch.from_numpy(npz["img_t1"].astype(np.float32)),
                "scan_t1": torch.from_numpy(npz["scan_t1"].astype(np.float32)),
                "scan_mask_t1": torch.from_numpy(npz["scan_mask_t1"].astype(np.float32)),
                "ego_t1": torch.from_numpy(npz["ego_t1"].astype(np.float32)),
            }


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "sample_file": [x["sample_file"] for x in batch],
        "stamp_t_ns": torch.tensor([x["stamp_t_ns"] for x in batch], dtype=torch.int64),
        "stamp_t1_ns": torch.tensor([x["stamp_t1_ns"] for x in batch], dtype=torch.int64),
        "delta": torch.tensor([x["delta"] for x in batch], dtype=torch.long),
    }
    for k in [
        "img_hist",
        "scan_hist",
        "scan_mask_hist",
        "ego_hist",
        "img_t1",
        "scan_t1",
        "scan_mask_t1",
        "ego_t1",
    ]:
        out[k] = torch.stack([x[k] for x in batch], dim=0)
    return out


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {
        "sample_file": batch["sample_file"],
        "stamp_t_ns": batch["stamp_t_ns"],
        "stamp_t1_ns": batch["stamp_t1_ns"],
    }
    for k in [
        "delta",
        "img_hist",
        "scan_hist",
        "scan_mask_hist",
        "ego_hist",
        "img_t1",
        "scan_t1",
        "scan_mask_t1",
        "ego_t1",
    ]:
        out[k] = batch[k].to(device, non_blocking=True)
    return out


def to_rgb_image(img_chw_norm: np.ndarray) -> np.ndarray:
    img = np.transpose(img_chw_norm, (1, 2, 0))
    img = img * IMAGENET_STD[None, None, :] + IMAGENET_MEAN[None, None, :]
    img = np.clip(img, 0.0, 1.0)
    return img


def make_metric_figures(df: list[dict[str, Any]], out_dir: Path, deltas: list[int]) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mse_box = out_dir / "test_mse_box_by_delta.png"
    cos_hist = out_dir / "test_cos_hist_by_delta.png"
    summary_bar = out_dir / "test_summary_bar_by_delta.png"

    arr_delta = np.asarray([int(r["delta"]) for r in df], dtype=np.int64)
    arr_mse = np.asarray([float(r["mse_zhat_vs_target"]) for r in df], dtype=np.float64)
    arr_cos = np.asarray([float(r["cos_zhat_vs_target"]) for r in df], dtype=np.float64)

    # boxplot
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    data = [arr_mse[arr_delta == d] for d in deltas]
    ax.boxplot(data, tick_labels=[f"delta={d}" for d in deltas], showfliers=False)
    ax.set_title("Test MSE Distribution by Delta")
    ax.set_ylabel("MSE(zhat, ztarget)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(mse_box, dpi=170)
    plt.close(fig)

    # cosine hist
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(1, 1, 1)
    for d, color in zip(deltas, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]):
        vals = arr_cos[arr_delta == d]
        ax.hist(vals, bins=30, alpha=0.55, label=f"delta={d}", color=color)
    ax.set_title("Test Cosine Similarity Histogram by Delta")
    ax.set_xlabel("cos(zhat, ztarget)")
    ax.set_ylabel("count")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(cos_hist, dpi=170)
    plt.close(fig)

    # summary bar
    mean_mse = [float(np.mean(arr_mse[arr_delta == d])) for d in deltas]
    mean_cos = [float(np.mean(arr_cos[arr_delta == d])) for d in deltas]
    x = np.arange(len(deltas))
    fig = plt.figure(figsize=(10, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    ax1.bar(x, mean_mse, color="#1f77b4")
    ax1.set_xticks(x, [str(d) for d in deltas])
    ax1.set_title("Mean Test MSE")
    ax1.set_xlabel("delta")
    ax1.grid(axis="y", alpha=0.2)
    ax2.bar(x, mean_cos, color="#ff7f0e")
    ax2.set_xticks(x, [str(d) for d in deltas])
    ax2.set_title("Mean Test Cosine")
    ax2.set_xlabel("delta")
    ax2.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(summary_bar, dpi=170)
    plt.close(fig)

    return {
        "test_mse_box_by_delta_png": str(mse_box.resolve()),
        "test_cos_hist_by_delta_png": str(cos_hist.resolve()),
        "test_summary_bar_by_delta_png": str(summary_bar.resolve()),
    }


def select_evenly(items: list[int], n: int) -> list[int]:
    if not items:
        return []
    if len(items) <= n:
        return items
    idx = np.linspace(0, len(items) - 1, n).astype(np.int64)
    return [items[int(i)] for i in idx]


def make_qualitative_figure(
    *,
    out_path: Path,
    data_dir_d3: Path,
    split_dir_d3: Path,
    data_dir_d5: Path,
    split_dir_d5: Path,
    num_rows: int,
) -> tuple[str | None, list[dict[str, Any]]]:
    rows_d3 = load_rows(split_dir_d3 / "test.csv")
    rows_d5 = load_rows(split_dir_d5 / "test.csv")
    by_stamp_d3 = {int(r["stamp_t_ns"]): r["sample_file"] for r in rows_d3}
    by_stamp_d5 = {int(r["stamp_t_ns"]): r["sample_file"] for r in rows_d5}
    common_stamps = sorted(set(by_stamp_d3.keys()) & set(by_stamp_d5.keys()))
    chosen = select_evenly(common_stamps, num_rows)
    if not chosen:
        return None, []

    selection_rows: list[dict[str, Any]] = []

    fig = plt.figure(figsize=(18, 3.2 * len(chosen)))
    for ridx, stamp_t in enumerate(chosen):
        p3 = data_dir_d3 / by_stamp_d3[stamp_t]
        p5 = data_dir_d5 / by_stamp_d5[stamp_t]
        selection_rows.append(
            {
                "row_index": int(ridx),
                "stamp_t_ns": int(stamp_t),
                "sample_file_d3": by_stamp_d3[stamp_t],
                "sample_file_d5": by_stamp_d5[stamp_t],
            }
        )
        with np.load(p3) as d3, np.load(p5) as d5:
            img_t = to_rgb_image(d3["img_hist"][-1])
            img_t3 = to_rgb_image(d3["img_t1"])
            img_t5 = to_rgb_image(d5["img_t1"])

            scan_t = d3["scan_hist"][-1]
            mask_t = d3["scan_mask_hist"][-1]
            scan_t3 = d3["scan_t1"]
            mask_t3 = d3["scan_mask_t1"]
            scan_t5 = d5["scan_t1"]
            mask_t5 = d5["scan_mask_t1"]

        base = ridx * 6
        ax0 = fig.add_subplot(len(chosen), 6, base + 1)
        ax1 = fig.add_subplot(len(chosen), 6, base + 2)
        ax2 = fig.add_subplot(len(chosen), 6, base + 3)
        ax3 = fig.add_subplot(len(chosen), 6, base + 4)
        ax4 = fig.add_subplot(len(chosen), 6, base + 5)
        ax5 = fig.add_subplot(len(chosen), 6, base + 6)

        ax0.imshow(img_t)
        ax0.set_title(f"t (stamp={stamp_t})")
        ax1.imshow(img_t3)
        ax1.set_title("t+3 image")
        ax2.imshow(img_t5)
        ax2.set_title("t+5 image")
        for ax in [ax0, ax1, ax2]:
            ax.axis("off")

        x = np.arange(scan_t.shape[0], dtype=np.int64)
        ax3.plot(x, scan_t, color="#1f77b4", linewidth=1.0)
        ax3.plot(x[mask_t < 0.5], scan_t[mask_t < 0.5], ".", color="#d62728", alpha=0.4, markersize=1.5)
        ax3.set_title("t scan")
        ax3.set_ylim(0.0, 1.05)
        ax3.grid(alpha=0.15)

        ax4.plot(x, scan_t3, color="#ff7f0e", linewidth=1.0)
        ax4.plot(x[mask_t3 < 0.5], scan_t3[mask_t3 < 0.5], ".", color="#d62728", alpha=0.4, markersize=1.5)
        ax4.set_title("t+3 scan")
        ax4.set_ylim(0.0, 1.05)
        ax4.grid(alpha=0.15)

        ax5.plot(x, scan_t5, color="#2ca02c", linewidth=1.0)
        ax5.plot(x[mask_t5 < 0.5], scan_t5[mask_t5 < 0.5], ".", color="#d62728", alpha=0.4, markersize=1.5)
        ax5.set_title("t+5 scan")
        ax5.set_ylim(0.0, 1.05)
        ax5.grid(alpha=0.15)

        for ax in [ax3, ax4, ax5]:
            ax.set_xlabel("beam idx")
            ax.set_ylabel("range norm")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return str(out_path.resolve()), selection_rows


def main() -> None:
    args = parse_args()
    data_dirs = parse_csv_paths(args.data_dirs)
    split_dirs = parse_csv_paths(args.split_dirs)
    deltas = parse_int_list(args.deltas)
    if not (len(data_dirs) == len(split_dirs) == len(deltas)):
        raise ValueError("Lengths of --data-dirs, --split-dirs, --deltas must match.")
    device = choose_device(args.device)

    refs = build_test_refs(data_dirs, split_dirs, deltas)
    dataset = MixedTestDataset(refs)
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
    use_modality_flags = bool(ckpt_args.get("use_modality_flags", True))
    delta_values = [int(x) for x in ckpt.get("delta_values", deltas)]
    delta_emb_dim = int(ckpt_args.get("delta_emb_dim", 32))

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
    predictor = DeltaPredictor(
        latent_dim=latent_dim,
        delta_values=delta_values,
        delta_emb_dim=delta_emb_dim,
    ).to(device)

    online_encoder.load_state_dict(ckpt["online_encoder"])
    target_encoder.load_state_dict(ckpt["target_encoder"])
    predictor.load_state_dict(ckpt["predictor"])
    online_encoder.eval()
    target_encoder.eval()
    predictor.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = args.out_dir / "predictions_test_mixed.csv"

    rows_out: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            b = to_device(batch, device)
            bsz = int(b["img_hist"].shape[0])
            modality_flags = None
            if use_modality_flags:
                modality_flags = torch.zeros((bsz, 3), device=device, dtype=b["img_hist"].dtype)
            z_t = online_encoder(
                b["img_hist"],
                b["scan_hist"],
                b["scan_mask_hist"],
                b["ego_hist"],
                modality_flags=modality_flags,
            )
            z_hat = predictor(z_t, b["delta"])
            z_t1_tar = target_encoder(
                b["img_t1"].unsqueeze(1),
                b["scan_t1"].unsqueeze(1),
                b["scan_mask_t1"].unsqueeze(1),
                b["ego_t1"].unsqueeze(1),
                modality_flags=modality_flags,
            )
            mse_each = torch.mean((z_hat - z_t1_tar) ** 2, dim=1)
            cos_each = F.cosine_similarity(z_hat, z_t1_tar, dim=1)
            for i in range(bsz):
                rows_out.append(
                    {
                        "sample_file": batch["sample_file"][i],
                        "stamp_t_ns": int(batch["stamp_t_ns"][i]),
                        "stamp_t1_ns": int(batch["stamp_t1_ns"][i]),
                        "delta": int(batch["delta"][i]),
                        "mse_zhat_vs_target": float(mse_each[i].item()),
                        "cos_zhat_vs_target": float(cos_each[i].item()),
                    }
                )

    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_file",
                "stamp_t_ns",
                "stamp_t1_ns",
                "delta",
                "mse_zhat_vs_target",
                "cos_zhat_vs_target",
            ],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    metric_figs = make_metric_figures(rows_out, args.out_dir, deltas=deltas)

    qual_path = args.out_dir / "test_qualitative_delta3_delta5.png"
    qual_png = None
    qual_selection: list[dict[str, Any]] = []
    if len(deltas) >= 2:
        # Use first two deltas for direct t+3/t+5 style comparison panel.
        qual_png, qual_selection = make_qualitative_figure(
            out_path=qual_path,
            data_dir_d3=data_dirs[0],
            split_dir_d3=split_dirs[0],
            data_dir_d5=data_dirs[1],
            split_dir_d5=split_dirs[1],
            num_rows=args.num_qualitative,
        )

    summary: dict[str, Any] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "device": str(device),
        "deltas": [int(d) for d in deltas],
        "count_total": len(rows_out),
        "per_delta": {},
        "artifacts": {
            "predictions_test_mixed_csv": str(pred_csv.resolve()),
            **metric_figs,
        },
    }
    for d in deltas:
        vals = [r for r in rows_out if int(r["delta"]) == int(d)]
        mse = [float(r["mse_zhat_vs_target"]) for r in vals]
        cos = [float(r["cos_zhat_vs_target"]) for r in vals]
        summary["per_delta"][str(int(d))] = {
            "count": len(vals),
            "mean_mse_zhat_vs_target": float(np.mean(mse)) if mse else float("nan"),
            "mean_cos_zhat_vs_target": float(np.mean(cos)) if cos else float("nan"),
            "std_mse_zhat_vs_target": float(np.std(mse)) if mse else float("nan"),
            "std_cos_zhat_vs_target": float(np.std(cos)) if cos else float("nan"),
        }

    if qual_png is not None:
        summary["artifacts"]["test_qualitative_delta3_delta5_png"] = qual_png
    if qual_selection:
        selection_csv = args.out_dir / "test_qualitative_selection.csv"
        with selection_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["row_index", "stamp_t_ns", "sample_file_d3", "sample_file_d5"],
            )
            writer.writeheader()
            writer.writerows(qual_selection)
        summary["artifacts"]["test_qualitative_selection_csv"] = str(selection_csv.resolve())

    with (args.out_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Stage J3 test evaluation finished.")
    print(f"  out_dir={args.out_dir}")
    for d in deltas:
        dsum = summary["per_delta"][str(int(d))]
        print(
            f"  delta={d} count={dsum['count']} "
            f"mean_mse={dsum['mean_mse_zhat_vs_target']:.6f} "
            f"mean_cos={dsum['mean_cos_zhat_vs_target']:.6f}"
        )


if __name__ == "__main__":
    main()
