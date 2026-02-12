from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize camera and 2D LiDAR at t and t+1 from test split."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/t1/test.csv"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/jepa_t1/figures_camera_lidar_t_t1_test"),
    )
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--pairs-per-figure", type=int, default=6)
    parser.add_argument("--selection", choices=["head", "even"], default="even")
    parser.add_argument(
        "--angle-min-rad",
        type=float,
        default=-math.pi / 2.0,
        help="Approximate min angle for 2D LiDAR projection.",
    )
    parser.add_argument(
        "--angle-max-rad",
        type=float,
        default=math.pi / 2.0,
        help="Approximate max angle for 2D LiDAR projection.",
    )
    parser.set_defaults(use_imagenet_denorm=True)
    parser.add_argument(
        "--no-imagenet-denorm",
        dest="use_imagenet_denorm",
        action="store_false",
        help="Disable ImageNet de-normalization for camera visualization.",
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
    seen: set[int] = set()
    chosen: list[int] = []
    for i in idx:
        if i not in seen:
            seen.add(i)
            chosen.append(i)
    while len(chosen) < k:
        for i in range(n):
            if i not in seen:
                seen.add(i)
                chosen.append(i)
            if len(chosen) >= k:
                break
    return [rows[i] for i in chosen[:k]]


def chw_to_hwc_image(chw: np.ndarray, imagenet_denorm: bool) -> np.ndarray:
    img = np.transpose(chw.astype(np.float32), (1, 2, 0))
    if imagenet_denorm:
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        img = img * std + mean
    return np.clip(img, 0.0, 1.0)


def chunk_list[T](items: list[T], chunk_size: int) -> list[list[T]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def scan_to_xy(scan: np.ndarray, mask: np.ndarray, angle_min: float, angle_max: float) -> tuple[np.ndarray, np.ndarray]:
    n = int(scan.shape[0])
    angles = np.linspace(angle_min, angle_max, num=n, dtype=np.float32)
    valid = mask > 0.5
    r = scan[valid]
    a = angles[valid]
    x = r * np.cos(a)
    y = r * np.sin(a)
    return x, y


def main() -> None:
    args = parse_args()
    rows = load_rows(args.split_csv)
    selected = select_rows(rows, args.num_samples, args.selection)
    if not selected:
        raise RuntimeError("No samples selected.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure_paths: list[str] = []
    records: list[dict[str, Any]] = []

    for fig_idx, chunk in enumerate(chunk_list(selected, max(1, args.pairs_per_figure))):
        nrows = len(chunk)
        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=4,
            figsize=(16, 3.2 * nrows),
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
                scan_t = npz["scan_hist"][-1].astype(np.float32)
                scan_t1 = npz["scan_t1"].astype(np.float32)
                mask_t = npz["scan_mask_hist"][-1].astype(np.float32)
                mask_t1 = npz["scan_mask_t1"].astype(np.float32)
                stamp_t = int(npz["stamp_t"])
                stamp_t1 = int(npz["stamp_t1"])

            vis_t = chw_to_hwc_image(img_t, imagenet_denorm=args.use_imagenet_denorm)
            vis_t1 = chw_to_hwc_image(img_t1, imagenet_denorm=args.use_imagenet_denorm)

            ax0, ax1, ax2, ax3 = axes[row_idx]
            ax0.imshow(vis_t)
            ax1.imshow(vis_t1)
            ax0.set_title(f"{sample_file} | camera t", fontsize=9)
            ax1.set_title(f"{sample_file} | camera t+1", fontsize=9)
            ax0.axis("off")
            ax1.axis("off")

            idx = np.arange(scan_t.shape[0])
            scan_t_plot = np.where(mask_t > 0.5, scan_t, np.nan)
            scan_t1_plot = np.where(mask_t1 > 0.5, scan_t1, np.nan)
            ax2.plot(idx, scan_t_plot, label="t", linewidth=1.0)
            ax2.plot(idx, scan_t1_plot, label="t+1", linewidth=1.0)
            ax2.set_ylim(0.0, 1.05)
            ax2.set_xlim(0, scan_t.shape[0] - 1)
            ax2.set_xlabel("beam index")
            ax2.set_ylabel("normalized range")
            ax2.set_title("2D LiDAR range profile", fontsize=9)
            ax2.grid(alpha=0.25)
            if row_idx == 0:
                ax2.legend(loc="upper right", fontsize=8)

            x_t, y_t = scan_to_xy(
                scan_t, mask_t, angle_min=args.angle_min_rad, angle_max=args.angle_max_rad
            )
            x_t1, y_t1 = scan_to_xy(
                scan_t1, mask_t1, angle_min=args.angle_min_rad, angle_max=args.angle_max_rad
            )
            ax3.scatter(x_t, y_t, s=4, alpha=0.5, label="t")
            ax3.scatter(x_t1, y_t1, s=4, alpha=0.5, label="t+1")
            ax3.set_aspect("equal", adjustable="box")
            ax3.set_xlim(-0.1, 1.05)
            ax3.set_ylim(-1.05, 1.05)
            ax3.set_xlabel("x (normalized)")
            ax3.set_ylabel("y (normalized)")
            ax3.set_title("2D LiDAR XY projection", fontsize=9)
            ax3.grid(alpha=0.25)
            if row_idx == 0:
                ax3.legend(loc="upper right", fontsize=8)

            records.append(
                {
                    "sample_file": sample_file,
                    "stamp_t_ns": stamp_t,
                    "stamp_t1_ns": stamp_t1,
                }
            )

        fig.tight_layout()
        out_path = args.out_dir / f"camera_lidar_t_t1_{fig_idx:03d}.png"
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        figure_paths.append(str(out_path.resolve()))

    summary = {
        "split_csv": str(args.split_csv.resolve()),
        "data_dir": str(args.data_dir.resolve()),
        "out_dir": str(args.out_dir.resolve()),
        "num_selected": len(selected),
        "pairs_per_figure": int(args.pairs_per_figure),
        "selection": args.selection,
        "angle_min_rad": float(args.angle_min_rad),
        "angle_max_rad": float(args.angle_max_rad),
        "use_imagenet_denorm": bool(args.use_imagenet_denorm),
        "figures": figure_paths,
        "samples": records,
    }
    summary_path = args.out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved camera + 2D LiDAR t/t+1 figures.")
    print(f"  selected_samples={len(selected)}")
    print(f"  figures={len(figure_paths)}")
    print(f"  out_dir={args.out_dir}")
    print(f"  summary={summary_path}")


if __name__ == "__main__":
    main()
