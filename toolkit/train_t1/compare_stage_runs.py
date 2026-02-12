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
        description="Compare two JEPA stage runs (diagnostics + infer + probe)."
    )
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--name-a", type=str, default="J1")
    parser.add_argument("--name-b", type=str, default="J2")
    parser.add_argument("--probe-subdir", type=str, default="probe_yaw_rate")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoothing-window", type=int, default=50)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing json: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing csv: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows in csv: {path}")
    return rows


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if x.size == 0:
        return x
    w = max(1, min(window, x.size))
    if w == 1:
        return x.copy()
    kernel = np.ones((w,), dtype=np.float64) / float(w)
    return np.convolve(x, kernel, mode="same")


def get_train_series(run_dir: Path, smoothing_window: int) -> dict[str, np.ndarray]:
    rows = load_csv_rows(run_dir / "metrics_train.csv")
    step = np.asarray([float(r["step"]) for r in rows], dtype=np.float64)
    series = {}
    for key in ["loss_pred", "std_min", "cos_p95"]:
        raw = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        series[f"{key}_raw"] = raw
        series[f"{key}_smooth"] = moving_average(raw, smoothing_window)
    series["step"] = step
    return series


def make_diag_plot(
    out_path: Path,
    a: dict[str, np.ndarray],
    b: dict[str, np.ndarray],
    name_a: str,
    name_b: str,
) -> None:
    fig = plt.figure(figsize=(12, 10))
    ax1 = fig.add_subplot(3, 1, 1)
    ax2 = fig.add_subplot(3, 1, 2)
    ax3 = fig.add_subplot(3, 1, 3)

    ax1.plot(a["step"], a["loss_pred_raw"], color="#1f77b4", alpha=0.16, linewidth=0.8)
    ax1.plot(a["step"], a["loss_pred_smooth"], color="#1f77b4", linewidth=2.0, label=f"{name_a} loss_pred")
    ax1.plot(b["step"], b["loss_pred_raw"], color="#ff7f0e", alpha=0.16, linewidth=0.8)
    ax1.plot(b["step"], b["loss_pred_smooth"], color="#ff7f0e", linewidth=2.0, label=f"{name_b} loss_pred")
    ax1.set_title("Train loss_pred (raw + smoothed)")
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss_pred")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=9)

    ax2.plot(a["step"], a["std_min_raw"], color="#1f77b4", alpha=0.16, linewidth=0.8)
    ax2.plot(a["step"], a["std_min_smooth"], color="#1f77b4", linewidth=2.0, label=f"{name_a} std_min")
    ax2.plot(b["step"], b["std_min_raw"], color="#ff7f0e", alpha=0.16, linewidth=0.8)
    ax2.plot(b["step"], b["std_min_smooth"], color="#ff7f0e", linewidth=2.0, label=f"{name_b} std_min")
    ax2.set_title("Train std_min (collapse diagnostic)")
    ax2.set_xlabel("step")
    ax2.set_ylabel("std_min")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=9)

    ax3.plot(a["step"], a["cos_p95_raw"], color="#1f77b4", alpha=0.16, linewidth=0.8)
    ax3.plot(a["step"], a["cos_p95_smooth"], color="#1f77b4", linewidth=2.0, label=f"{name_a} cos_p95")
    ax3.plot(b["step"], b["cos_p95_raw"], color="#ff7f0e", alpha=0.16, linewidth=0.8)
    ax3.plot(b["step"], b["cos_p95_smooth"], color="#ff7f0e", linewidth=2.0, label=f"{name_b} cos_p95")
    ax3.set_title("Train cosine p95")
    ax3.set_xlabel("step")
    ax3.set_ylabel("cosine")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def collect_run_summary(run_dir: Path, probe_subdir: str) -> dict[str, Any]:
    stage_report = load_json(run_dir / "stage_j1_report.json")
    infer_summary = load_json(run_dir / "infer_test" / "infer_summary.json")
    probe_summary = load_json(run_dir / probe_subdir / "probe_yaw_rate_summary.json")
    return {
        "run_dir": str(run_dir.resolve()),
        "stage_report": stage_report,
        "infer_summary": infer_summary,
        "probe_summary": probe_summary,
    }


def make_markdown(
    out_path: Path,
    name_a: str,
    name_b: str,
    a: dict[str, Any],
    b: dict[str, Any],
    plot_path: Path,
) -> None:
    a_probe_test = a["probe_summary"]["metrics_probe"]["test"]
    b_probe_test = b["probe_summary"]["metrics_probe"]["test"]
    a_infer = a["infer_summary"]
    b_infer = b["infer_summary"]
    a_stage = a["stage_report"]
    b_stage = b["stage_report"]

    lines: list[str] = []
    lines.append(f"# {name_a} vs {name_b} Comparison")
    lines.append("")
    lines.append("## Stage Criteria")
    lines.append(f"- {name_a} stage_pass: `{a_stage.get('stage_j1_pass')}`")
    lines.append(f"- {name_b} stage_pass: `{b_stage.get('stage_j1_pass')}`")
    lines.append("")
    lines.append("## Test Inference (z_hat vs z_target)")
    lines.append(f"- {name_a}: mean_mse `{a_infer['mean_mse_zhat_vs_target']:.6f}`, mean_cos `{a_infer['mean_cos_zhat_vs_target']:.6f}`")
    lines.append(f"- {name_b}: mean_mse `{b_infer['mean_mse_zhat_vs_target']:.6f}`, mean_cos `{b_infer['mean_cos_zhat_vs_target']:.6f}`")
    lines.append("")
    lines.append("## Frozen Probe (yaw_rate, test)")
    lines.append(
        f"- {name_a}: RMSE `{a_probe_test['rmse']:.6f}`, R2 `{a_probe_test['r2']:.6f}`, Pearson `{a_probe_test['pearson']:.6f}`"
    )
    lines.append(
        f"- {name_b}: RMSE `{b_probe_test['rmse']:.6f}`, R2 `{b_probe_test['r2']:.6f}`, Pearson `{b_probe_test['pearson']:.6f}`"
    )
    lines.append("")
    lines.append("## Delta (B - A)")
    lines.append(
        f"- infer mean_mse: `{b_infer['mean_mse_zhat_vs_target'] - a_infer['mean_mse_zhat_vs_target']:+.6f}`"
    )
    lines.append(
        f"- infer mean_cos: `{b_infer['mean_cos_zhat_vs_target'] - a_infer['mean_cos_zhat_vs_target']:+.6f}`"
    )
    lines.append(f"- probe RMSE: `{b_probe_test['rmse'] - a_probe_test['rmse']:+.6f}`")
    lines.append(f"- probe R2: `{b_probe_test['r2'] - a_probe_test['r2']:+.6f}`")
    lines.append(f"- probe Pearson: `{b_probe_test['pearson'] - a_probe_test['pearson']:+.6f}`")
    lines.append("")
    lines.append("## Diagnostic Plot")
    lines.append(f"- `{plot_path.resolve()}`")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    run_a = collect_run_summary(args.run_a, probe_subdir=args.probe_subdir)
    run_b = collect_run_summary(args.run_b, probe_subdir=args.probe_subdir)

    series_a = get_train_series(args.run_a, smoothing_window=args.smoothing_window)
    series_b = get_train_series(args.run_b, smoothing_window=args.smoothing_window)
    diag_plot = args.out_dir / "compare_train_diagnostics.png"
    make_diag_plot(
        diag_plot,
        a=series_a,
        b=series_b,
        name_a=args.name_a,
        name_b=args.name_b,
    )

    summary_json = args.out_dir / "compare_summary.json"
    summary = {
        "name_a": args.name_a,
        "name_b": args.name_b,
        "run_a": run_a,
        "run_b": run_b,
        "artifacts": {
            "compare_train_diagnostics_png": str(diag_plot.resolve()),
        },
    }
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    summary_md = args.out_dir / "compare_report.md"
    make_markdown(
        summary_md,
        name_a=args.name_a,
        name_b=args.name_b,
        a=run_a,
        b=run_b,
        plot_path=diag_plot,
    )

    print("Comparison complete.")
    print(f"  summary_json={summary_json}")
    print(f"  summary_md={summary_md}")
    print(f"  diag_plot={diag_plot}")


if __name__ == "__main__":
    main()
