from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize J3 weighted-hard sampling profile.")
    parser.add_argument(
        "--profile-npz",
        type=Path,
        required=True,
        help="Path to train_sampling_profile.npz",
    )
    parser.add_argument(
        "--sampler-stats-json",
        type=Path,
        default=None,
        help="Optional sampler_stats.json path from training output.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def load_stats(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def weighted_hist_density(x: np.ndarray, w: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hist, edges = np.histogram(x, bins=bins, weights=w, density=False)
    total = float(np.sum(hist)) + 1e-12
    density = hist / total
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, density


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats = load_stats(args.sampler_stats_json)

    with np.load(args.profile_npz) as npz:
        delta = np.asarray(npz["delta"], dtype=np.int64)
        yaw = np.asarray(npz["yaw_delta_abs"], dtype=np.float64)
        scan = np.asarray(npz["scan_l1_change"], dtype=np.float64)
        img = np.asarray(npz["img_abs_change"], dtype=np.float64)
        high_yaw = np.asarray(npz["high_yaw_mask"], dtype=np.uint8) > 0
        d5_hard = np.asarray(npz["delta5_hard_mask"], dtype=np.uint8) > 0
        w = np.asarray(npz["sample_weight"], dtype=np.float64)

    p = w / (np.sum(w) + 1e-12)
    is_d5 = delta == 5

    # 1) yaw distribution: unweighted vs weighted
    bins = np.linspace(float(np.min(yaw)), float(np.max(yaw)) + 1e-8, 40)
    c_u, d_u = weighted_hist_density(yaw, np.ones_like(yaw), bins)
    c_w, d_w = weighted_hist_density(yaw, p, bins)
    fig = plt.figure(figsize=(8, 4.8))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(c_u, d_u, label="unweighted", color="#1f77b4")
    ax.plot(c_w, d_w, label="weighted(expected)", color="#d62728")
    ax.set_title("Yaw Change Distribution (Train)")
    ax.set_xlabel("|yaw(t+delta)-yaw(t)|")
    ax.set_ylabel("density")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    yaw_png = args.out_dir / "yaw_distribution_unweighted_vs_weighted.png"
    fig.savefig(yaw_png, dpi=170)
    plt.close(fig)

    # 2) ratio bar
    ratio_u = {
        "delta5": float(np.mean(is_d5.astype(np.float64))),
        "high_yaw": float(np.mean(high_yaw.astype(np.float64))),
        "delta5_hard": float(np.mean(d5_hard.astype(np.float64))),
    }
    ratio_w = {
        "delta5": float(np.sum(p[is_d5])),
        "high_yaw": float(np.sum(p[high_yaw])),
        "delta5_hard": float(np.sum(p[d5_hard])),
    }
    keys = ["delta5", "high_yaw", "delta5_hard"]
    x = np.arange(len(keys))
    fig = plt.figure(figsize=(7.4, 4.8))
    ax = fig.add_subplot(1, 1, 1)
    ax.bar(x - 0.17, [ratio_u[k] for k in keys], width=0.34, label="unweighted", color="#1f77b4")
    ax.bar(x + 0.17, [ratio_w[k] for k in keys], width=0.34, label="weighted(expected)", color="#ff7f0e")
    ax.set_xticks(x, keys)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("ratio")
    ax.set_title("Sampling Ratio Shift")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    ratio_png = args.out_dir / "sampling_ratio_shift.png"
    fig.savefig(ratio_png, dpi=170)
    plt.close(fig)

    # 3) delta5 scatter (yaw vs scan), hard points
    fig = plt.figure(figsize=(7.2, 5.4))
    ax = fig.add_subplot(1, 1, 1)
    if np.any(is_d5):
        ax.scatter(
            yaw[is_d5 & (~d5_hard)],
            scan[is_d5 & (~d5_hard)],
            s=8,
            alpha=0.25,
            color="#1f77b4",
            label="delta5 normal",
        )
        ax.scatter(
            yaw[is_d5 & d5_hard],
            scan[is_d5 & d5_hard],
            s=14,
            alpha=0.75,
            color="#d62728",
            label="delta5 hard",
        )
    ax.set_xlabel("|yaw(t+delta)-yaw(t)|")
    ax.set_ylabel("scan L1 change")
    ax.set_title("Delta5 Hard Region (Train)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    scatter_png = args.out_dir / "delta5_hard_scatter.png"
    fig.savefig(scatter_png, dpi=170)
    plt.close(fig)

    summary: dict[str, Any] = {
        "n_samples": int(delta.shape[0]),
        "ratio_unweighted": ratio_u,
        "ratio_weighted_expected": ratio_w,
        "feature_summary": {
            "yaw_delta_abs_mean": float(np.mean(yaw)),
            "yaw_delta_abs_p80": float(np.quantile(yaw, 0.8)),
            "scan_l1_change_mean": float(np.mean(scan)),
            "scan_l1_change_p80": float(np.quantile(scan, 0.8)),
            "img_abs_change_mean": float(np.mean(img)),
            "img_abs_change_p80": float(np.quantile(img, 0.8)),
        },
        "stats_from_train": stats,
        "artifacts": {
            "yaw_distribution_png": str(yaw_png.resolve()),
            "sampling_ratio_shift_png": str(ratio_png.resolve()),
            "delta5_hard_scatter_png": str(scatter_png.resolve()),
        },
    }
    with (args.out_dir / "sampling_profile_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Sampling profile visualization complete.")
    print(f"  out_dir={args.out_dir}")
    print(
        "  ratio_unweighted="
        f"(delta5={ratio_u['delta5']:.3f}, high_yaw={ratio_u['high_yaw']:.3f}, delta5_hard={ratio_u['delta5_hard']:.3f})"
    )
    print(
        "  ratio_weighted_expected="
        f"(delta5={ratio_w['delta5']:.3f}, high_yaw={ratio_w['high_yaw']:.3f}, delta5_hard={ratio_w['delta5_hard']:.3f})"
    )


if __name__ == "__main__":
    main()
