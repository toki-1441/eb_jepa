from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot t and t+1 image pairs from test split NPZ files."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/t1/test.csv"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/jepa_t1/figures_t_t1_test"),
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=16,
        help="Number of test samples to visualize.",
    )
    parser.add_argument(
        "--pairs-per-figure",
        type=int,
        default=8,
        help="How many (t, t+1) pairs to place in one figure.",
    )
    parser.add_argument(
        "--selection",
        choices=["head", "even"],
        default="even",
        help="How to pick samples from split csv.",
    )
    parser.add_argument(
        "--use-imagenet-denorm",
        action="store_true",
        default=True,
        help="Apply ImageNet de-normalization before plotting.",
    )
    parser.add_argument(
        "--no-imagenet-denorm",
        dest="use_imagenet_denorm",
        action="store_false",
        help="Disable ImageNet de-normalization.",
    )
    return parser.parse_args()


def load_rows(split_csv: Path) -> list[dict[str, str]]:
    if not split_csv.exists():
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")
    with split_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader]
    if not rows:
        raise RuntimeError(f"No rows in split CSV: {split_csv}")
    return rows


def select_rows(rows: list[dict[str, str]], num_samples: int, mode: str) -> list[dict[str, str]]:
    n = len(rows)
    k = min(num_samples, n)
    if k <= 0:
        return []
    if mode == "head":
        return rows[:k]
    if k == 1:
        return [rows[0]]
    idx = np.linspace(0, n - 1, num=k)
    idx = np.round(idx).astype(int).tolist()
    # keep order and remove duplicates
    seen: set[int] = set()
    unique_idx: list[int] = []
    for i in idx:
        if i not in seen:
            seen.add(i)
            unique_idx.append(i)
    while len(unique_idx) < k:
        for i in range(n):
            if i not in seen:
                seen.add(i)
                unique_idx.append(i)
            if len(unique_idx) >= k:
                break
    return [rows[i] for i in unique_idx[:k]]


def chw_to_hwc_image(chw: np.ndarray, imagenet_denorm: bool) -> np.ndarray:
    img = np.transpose(chw.astype(np.float32), (1, 2, 0))
    if imagenet_denorm:
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        img = img * std + mean
    img = np.clip(img, 0.0, 1.0)
    return img


def chunk_list[T](items: list[T], chunk_size: int) -> list[list[T]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def main() -> None:
    args = parse_args()
    rows = load_rows(args.split_csv)
    selected = select_rows(rows, args.num_samples, args.selection)
    if not selected:
        raise RuntimeError("No samples selected for plotting.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []
    records: list[dict[str, Any]] = []

    chunks = chunk_list(selected, max(1, args.pairs_per_figure))
    for fig_idx, chunk in enumerate(chunks):
        nrows = len(chunk)
        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=2,
            figsize=(10, 2.8 * nrows),
            squeeze=False,
        )

        for row_idx, row in enumerate(chunk):
            sample_file = row["sample_file"]
            sample_path = args.data_dir / sample_file
            if not sample_path.exists():
                raise FileNotFoundError(f"Sample not found: {sample_path}")
            with np.load(sample_path) as npz:
                img_t = npz["img_hist"][-1]
                img_t1 = npz["img_t1"]
                stamp_t = int(npz["stamp_t"])
                stamp_t1 = int(npz["stamp_t1"])

            vis_t = chw_to_hwc_image(img_t, imagenet_denorm=args.use_imagenet_denorm)
            vis_t1 = chw_to_hwc_image(img_t1, imagenet_denorm=args.use_imagenet_denorm)

            ax_t = axes[row_idx, 0]
            ax_t1 = axes[row_idx, 1]
            ax_t.imshow(vis_t)
            ax_t1.imshow(vis_t1)
            ax_t.set_title(f"{sample_file} | t", fontsize=9)
            ax_t1.set_title(f"{sample_file} | t+1", fontsize=9)
            ax_t.axis("off")
            ax_t1.axis("off")

            records.append(
                {
                    "sample_file": sample_file,
                    "stamp_t_ns": stamp_t,
                    "stamp_t1_ns": stamp_t1,
                }
            )

        fig.tight_layout()
        out_path = args.out_dir / f"t_t1_comparison_{fig_idx:03d}.png"
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        figures.append(str(out_path.resolve()))

    summary = {
        "split_csv": str(args.split_csv.resolve()),
        "data_dir": str(args.data_dir.resolve()),
        "out_dir": str(args.out_dir.resolve()),
        "num_selected": len(selected),
        "pairs_per_figure": int(args.pairs_per_figure),
        "selection": args.selection,
        "use_imagenet_denorm": bool(args.use_imagenet_denorm),
        "figures": figures,
        "samples": records,
    }
    summary_path = args.out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved t vs t+1 comparison figures.")
    print(f"  selected_samples={len(selected)}")
    print(f"  figures={len(figures)}")
    print(f"  out_dir={args.out_dir}")
    print(f"  summary={summary_path}")


if __name__ == "__main__":
    main()
