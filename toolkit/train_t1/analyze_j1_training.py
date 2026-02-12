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
        description="Analyze Stage J1 training logs and generate plots/report."
    )
    parser.add_argument("--run-dir", type=Path, default=Path("runs/jepa_t1_stage_j1"))
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--val-csv", type=Path, default=None)
    parser.add_argument("--smoothing-window", type=int, default=50)
    parser.add_argument(
        "--std-min-threshold",
        type=float,
        default=0.01,
        help="Collapse suspicion threshold for std_min.",
    )
    parser.add_argument(
        "--cos-p95-threshold",
        type=float,
        default=0.90,
        help="Collapse suspicion threshold for cosine p95.",
    )
    parser.add_argument(
        "--tail-ratio",
        type=float,
        default=0.1,
        help="Ratio of tail/head section for trend comparison.",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader]
    if not rows:
        raise RuntimeError(f"No rows in CSV: {path}")
    return rows


def to_float_array(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.asarray([float(r[key]) for r in rows], dtype=np.float64)


def maybe_float_array(rows: list[dict[str, str]], key: str) -> np.ndarray | None:
    if not rows or key not in rows[0]:
        return None
    return np.asarray([float(r[key]) for r in rows], dtype=np.float64)


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if x.size == 0:
        return x
    w = max(1, min(window, x.size))
    if w == 1:
        return x.copy()
    kernel = np.ones((w,), dtype=np.float64) / float(w)
    return np.convolve(x, kernel, mode="same")


def make_tail_head_means(x: np.ndarray, tail_ratio: float) -> tuple[float, float, int]:
    n = x.size
    k = max(1, int(math.floor(n * tail_ratio)))
    head = float(np.mean(x[:k]))
    tail = float(np.mean(x[-k:]))
    return head, tail, k


def save_train_plots(
    out_dir: Path,
    step: np.ndarray,
    train: dict[str, np.ndarray],
    smooth: dict[str, np.ndarray],
    lr: np.ndarray | None,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)

    loss_plot = out_dir / "loss_train_step.png"
    diag_plot = out_dir / "diagnostics_train_step.png"

    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2)

    for k, color in [
        ("loss_total", "#1f77b4"),
        ("loss_pred", "#ff7f0e"),
        ("loss_var", "#2ca02c"),
        ("loss_cov", "#d62728"),
    ]:
        ax1.plot(step, train[k], color=color, alpha=0.18, linewidth=0.8)
        ax1.plot(step, smooth[k], color=color, linewidth=2.0, label=f"{k} (smoothed)")
    ax1.set_title("Stage J1 Train Loss Curves (step)")
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8)

    ax2.plot(step, smooth["loss_pred"], color="#ff7f0e", linewidth=2.0, label="loss_pred")
    ax2.plot(step, smooth["std_mean"], color="#1f77b4", linewidth=2.0, label="std_mean")
    ax2.plot(step, smooth["std_min"], color="#2ca02c", linewidth=2.0, label="std_min")
    ax2.plot(step, smooth["cos_p95"], color="#d62728", linewidth=2.0, label="cos_p95")
    if lr is not None:
        ax2_t = ax2.twinx()
        ax2_t.plot(step, lr, color="#7f7f7f", linewidth=1.2, alpha=0.8, label="lr")
        ax2_t.set_ylabel("lr")
    ax2.set_title("Stage J1 Key Diagnostics (smoothed)")
    ax2.set_xlabel("step")
    ax2.set_ylabel("value")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(loss_plot, dpi=170)
    plt.close(fig)

    fig = plt.figure(figsize=(12, 8))
    bx1 = fig.add_subplot(2, 1, 1)
    bx2 = fig.add_subplot(2, 1, 2)

    bx1.plot(step, train["std_mean"], color="#1f77b4", alpha=0.2, linewidth=0.8)
    bx1.plot(step, smooth["std_mean"], color="#1f77b4", linewidth=2.0, label="std_mean")
    bx1.plot(step, train["std_min"], color="#2ca02c", alpha=0.2, linewidth=0.8)
    bx1.plot(step, smooth["std_min"], color="#2ca02c", linewidth=2.0, label="std_min")
    bx1.set_title("Latent Std Diagnostics (train)")
    bx1.set_xlabel("step")
    bx1.set_ylabel("std")
    bx1.grid(alpha=0.25)
    bx1.legend(loc="upper right", fontsize=8)

    bx2.plot(step, train["cos_mean"], color="#9467bd", alpha=0.2, linewidth=0.8)
    bx2.plot(step, smooth["cos_mean"], color="#9467bd", linewidth=2.0, label="cos_mean")
    bx2.plot(step, train["cos_p95"], color="#d62728", alpha=0.2, linewidth=0.8)
    bx2.plot(step, smooth["cos_p95"], color="#d62728", linewidth=2.0, label="cos_p95")
    bx2.plot(step, train["cos_max"], color="#8c564b", alpha=0.2, linewidth=0.8)
    bx2.plot(step, smooth["cos_max"], color="#8c564b", linewidth=2.0, label="cos_max")
    bx2.set_title("Cosine Similarity Diagnostics (train)")
    bx2.set_xlabel("step")
    bx2.set_ylabel("cosine")
    bx2.grid(alpha=0.25)
    bx2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(diag_plot, dpi=170)
    plt.close(fig)

    return {
        "loss_train_step_png": str(loss_plot.resolve()),
        "diagnostics_train_step_png": str(diag_plot.resolve()),
    }


def save_val_plot(out_dir: Path, epoch: np.ndarray, val: dict[str, np.ndarray]) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "val_epoch_metrics.png"
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2)

    for k, color in [
        ("loss_total", "#1f77b4"),
        ("loss_pred", "#ff7f0e"),
        ("loss_var", "#2ca02c"),
        ("loss_cov", "#d62728"),
    ]:
        ax1.plot(epoch, val[k], color=color, marker="o", linewidth=1.8, label=k)
    ax1.set_title("Validation Loss by Epoch")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8)

    for k, color in [
        ("std_mean", "#1f77b4"),
        ("std_min", "#2ca02c"),
        ("cos_p95", "#d62728"),
        ("offdiag_cov_abs_mean", "#9467bd"),
    ]:
        ax2.plot(epoch, val[k], color=color, marker="o", linewidth=1.8, label=k)
    ax2.set_title("Validation Diagnostics by Epoch")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("value")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return str(out_path.resolve())


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    train_csv = args.train_csv or (run_dir / "metrics_train.csv")
    val_csv = args.val_csv or (run_dir / "metrics_val.csv")

    train_rows = read_csv_rows(train_csv)
    val_rows = read_csv_rows(val_csv)

    step = to_float_array(train_rows, "step")
    epoch_step = to_float_array(train_rows, "epoch")
    train = {
        "loss_total": to_float_array(train_rows, "loss_total"),
        "loss_pred": to_float_array(train_rows, "loss_pred"),
        "loss_var": to_float_array(train_rows, "loss_var"),
        "loss_cov": to_float_array(train_rows, "loss_cov"),
        "std_mean": to_float_array(train_rows, "std_mean"),
        "std_min": to_float_array(train_rows, "std_min"),
        "offdiag_cov_abs_mean": to_float_array(train_rows, "offdiag_cov_abs_mean"),
        "cos_mean": to_float_array(train_rows, "cos_mean"),
        "cos_p95": to_float_array(train_rows, "cos_p95"),
        "cos_max": to_float_array(train_rows, "cos_max"),
    }
    smooth = {k: moving_average(v, args.smoothing_window) for k, v in train.items()}

    val_epoch = to_float_array(val_rows, "epoch")
    val = {
        "loss_total": to_float_array(val_rows, "loss_total"),
        "loss_pred": to_float_array(val_rows, "loss_pred"),
        "loss_var": to_float_array(val_rows, "loss_var"),
        "loss_cov": to_float_array(val_rows, "loss_cov"),
        "std_mean": to_float_array(val_rows, "std_mean"),
        "std_min": to_float_array(val_rows, "std_min"),
        "offdiag_cov_abs_mean": to_float_array(val_rows, "offdiag_cov_abs_mean"),
        "cos_mean": to_float_array(val_rows, "cos_mean"),
        "cos_p95": to_float_array(val_rows, "cos_p95"),
        "cos_max": to_float_array(val_rows, "cos_max"),
    }

    lr = maybe_float_array(train_rows, "lr")
    figs = save_train_plots(run_dir, step=step, train=train, smooth=smooth, lr=lr)
    val_plot = save_val_plot(run_dir, epoch=val_epoch, val=val)

    pred_head, pred_tail, k = make_tail_head_means(smooth["loss_pred"], args.tail_ratio)
    std_head, std_tail, _ = make_tail_head_means(smooth["std_min"], args.tail_ratio)
    cos_head, cos_tail, _ = make_tail_head_means(smooth["cos_p95"], args.tail_ratio)
    drop_ratio = (pred_head - pred_tail) / pred_head if pred_head > 1e-12 else float("nan")
    peak_idx = int(np.argmax(smooth["loss_pred"]))
    peak_step = int(step[peak_idx])
    peak_loss_pred = float(smooth["loss_pred"][peak_idx])
    tail_mean = float(np.mean(smooth["loss_pred"][-k:]))
    drop_from_peak = (
        (peak_loss_pred - tail_mean) / peak_loss_pred if peak_loss_pred > 1e-12 else float("nan")
    )

    report = {
        "run_dir": str(run_dir.resolve()),
        "train_csv": str(train_csv.resolve()),
        "val_csv": str(val_csv.resolve()),
        "smoothing_window": int(args.smoothing_window),
        "tail_ratio": float(args.tail_ratio),
        "head_tail_window_size": int(k),
        "metrics": {
            "loss_pred_head_mean": pred_head,
            "loss_pred_tail_mean": pred_tail,
            "loss_pred_relative_drop_ratio": drop_ratio,
            "loss_pred_peak_value_smoothed": peak_loss_pred,
            "loss_pred_peak_step": peak_step,
            "loss_pred_tail_mean_smoothed": tail_mean,
            "loss_pred_drop_from_peak_ratio": drop_from_peak,
            "std_min_head_mean": std_head,
            "std_min_tail_mean": std_tail,
            "std_min_tail_min_raw": float(np.min(train["std_min"][-k:])),
            "cos_p95_head_mean": cos_head,
            "cos_p95_tail_mean": cos_tail,
            "cos_p95_tail_max_raw": float(np.max(train["cos_p95"][-k:])),
            "val_loss_pred_first": float(val["loss_pred"][0]),
            "val_loss_pred_last": float(val["loss_pred"][-1]),
            "val_std_min_last": float(val["std_min"][-1]),
            "val_cos_p95_last": float(val["cos_p95"][-1]),
        },
        "criteria": {
            "loss_pred_decreasing_head_to_tail": bool(pred_tail < pred_head),
            "loss_pred_reduced_from_peak": bool(tail_mean < peak_loss_pred),
            "std_min_maintained": bool(np.min(train["std_min"][-k:]) >= args.std_min_threshold),
            "cosine_not_high_plateau": bool(
                np.mean(train["cos_p95"][-k:]) < args.cos_p95_threshold
            ),
            "std_min_threshold": float(args.std_min_threshold),
            "cos_p95_threshold": float(args.cos_p95_threshold),
        },
        "figures": {
            **figs,
            "val_epoch_metrics_png": val_plot,
        },
    }
    report["stage_j1_pass"] = bool(
        report["criteria"]["loss_pred_reduced_from_peak"]
        and report["criteria"]["std_min_maintained"]
        and report["criteria"]["cosine_not_high_plateau"]
    )

    report_path = run_dir / "stage_j1_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Stage J1 analysis complete.")
    print(f"  run_dir={run_dir}")
    print(f"  loss_pred_head_mean={pred_head:.6f}")
    print(f"  loss_pred_tail_mean={pred_tail:.6f}")
    print(f"  loss_pred_relative_drop={drop_ratio:.4f}")
    print(f"  std_min_tail_min_raw={np.min(train['std_min'][-k:]):.6f}")
    print(f"  cos_p95_tail_mean={np.mean(train['cos_p95'][-k:]):.6f}")
    print(f"  stage_j1_pass={report['stage_j1_pass']}")
    print(f"  report={report_path}")


if __name__ == "__main__":
    main()
