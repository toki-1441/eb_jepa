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
        description="Summarize J3 reproducibility and delta(3/5) probe results."
    )
    parser.add_argument(
        "--run-dirs",
        type=str,
        default="runs/jepa_j3_mix_d35,runs/jepa_j3_mix_d35_seed123,runs/jepa_j3_mix_d35_seed777",
    )
    parser.add_argument("--run-labels", type=str, default="seed42,seed123,seed777")
    parser.add_argument("--deltas", type=str, default="3,5")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/j3_repro_probe_summary"))
    return parser.parse_args()


def parse_list(text: str) -> list[str]:
    vals = [x.strip() for x in text.split(",") if x.strip()]
    if not vals:
        raise ValueError("Empty list.")
    return vals


def parse_int_list(text: str) -> list[int]:
    vals = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not vals:
        raise ValueError("Empty int list.")
    return vals


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_val_best(run_dir: Path) -> dict[str, float]:
    rows = list(csv.DictReader((run_dir / "metrics_val.csv").open("r", encoding="utf-8", newline="")))
    if not rows:
        raise RuntimeError(f"No rows in {run_dir / 'metrics_val.csv'}")
    best = min(rows, key=lambda r: float(r["loss_total"]))
    out = {
        "best_epoch": float(best["epoch"]),
        "best_val_loss_total": float(best["loss_total"]),
        "best_val_loss_pred": float(best["loss_pred"]),
    }
    for k, v in best.items():
        if k.startswith("loss_pred_d"):
            out[k] = float(v)
    return out


def make_plot_latent(rows: list[dict[str, Any]], deltas: list[int], out_path: Path) -> str:
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    width = 0.35
    for i, d in enumerate(deltas):
        mse = [r[f"latent_mse_d{d}"] for r in rows]
        cos = [r[f"latent_cos_d{d}"] for r in rows]
        offset = (i - (len(deltas) - 1) / 2) * width
        ax1.bar(x + offset, mse, width=width, label=f"delta={d}")
        ax2.bar(x + offset, cos, width=width, label=f"delta={d}")
    ax1.set_xticks(x, labels)
    ax1.set_title("Test Latent MSE by Seed")
    ax1.grid(axis="y", alpha=0.2)
    ax2.set_xticks(x, labels)
    ax2.set_title("Test Latent Cosine by Seed")
    ax2.grid(axis="y", alpha=0.2)
    ax1.legend()
    ax2.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return str(out_path.resolve())


def make_plot_probe(rows: list[dict[str, Any]], deltas: list[int], out_path: Path) -> str:
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    width = 0.35
    for i, d in enumerate(deltas):
        r2 = [r[f"probe_r2_d{d}"] for r in rows]
        rmse = [r[f"probe_rmse_d{d}"] for r in rows]
        offset = (i - (len(deltas) - 1) / 2) * width
        ax1.bar(x + offset, r2, width=width, label=f"delta={d}")
        ax2.bar(x + offset, rmse, width=width, label=f"delta={d}")
    ax1.axhline(0.0, color="black", linewidth=1.0, alpha=0.4)
    ax1.set_xticks(x, labels)
    ax1.set_title("Probe Test R2 by Seed")
    ax1.grid(axis="y", alpha=0.2)
    ax2.set_xticks(x, labels)
    ax2.set_title("Probe Test RMSE by Seed")
    ax2.grid(axis="y", alpha=0.2)
    ax1.legend()
    ax2.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return str(out_path.resolve())


def make_plot_val(rows: list[dict[str, Any]], out_path: Path) -> str:
    labels = [r["label"] for r in rows]
    best_val = [r["best_val_loss_total"] for r in rows]
    best_epoch = [r["best_epoch"] for r in rows]
    x = np.arange(len(labels))
    fig = plt.figure(figsize=(10, 4.5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    ax1.bar(x, best_val, color="#1f77b4")
    ax1.set_xticks(x, labels)
    ax1.set_title("Best Val loss_total")
    ax1.grid(axis="y", alpha=0.2)
    ax2.bar(x, best_epoch, color="#ff7f0e")
    ax2.set_xticks(x, labels)
    ax2.set_title("Best Epoch")
    ax2.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return str(out_path.resolve())


def stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "cv": float(np.std(arr) / (np.mean(arr) + 1e-12)),
    }


def main() -> None:
    args = parse_args()
    run_dirs = [Path(x) for x in parse_list(args.run_dirs)]
    labels = parse_list(args.run_labels)
    deltas = parse_int_list(args.deltas)
    if len(run_dirs) != len(labels):
        raise ValueError("--run-dirs and --run-labels length mismatch.")

    rows: list[dict[str, Any]] = []
    for run_dir, label in zip(run_dirs, labels):
        eval_summary = load_json(run_dir / "eval_test" / "eval_summary.json")
        stage_diag = load_json(run_dir / "stage_j1_report.json")
        best = load_val_best(run_dir)
        row: dict[str, Any] = {
            "label": label,
            "run_dir": str(run_dir.resolve()),
            "stage_pass": bool(stage_diag.get("stage_j1_pass", False)),
            "std_min_tail_min_raw": float(stage_diag["metrics"]["std_min_tail_min_raw"]),
            "cos_p95_tail_mean": float(stage_diag["metrics"]["cos_p95_tail_mean"]),
            "best_epoch": float(best["best_epoch"]),
            "best_val_loss_total": float(best["best_val_loss_total"]),
            "best_val_loss_pred": float(best["best_val_loss_pred"]),
        }
        for d in deltas:
            per = eval_summary["per_delta"][str(d)]
            row[f"latent_mse_d{d}"] = float(per["mean_mse_zhat_vs_target"])
            row[f"latent_cos_d{d}"] = float(per["mean_cos_zhat_vs_target"])

            probe = load_json(run_dir / f"probe_yaw_rate_d{d}" / "probe_yaw_rate_summary.json")
            t = probe["metrics_probe"]["test"]
            b = probe["metrics_baseline_yaw_t"]["test"]
            row[f"probe_rmse_d{d}"] = float(t["rmse"])
            row[f"probe_r2_d{d}"] = float(t["r2"])
            row[f"probe_pearson_d{d}"] = float(t["pearson"])
            row[f"probe_baseline_yawt_rmse_d{d}"] = float(b["rmse"])
            row[f"probe_baseline_yawt_r2_d{d}"] = float(b["r2"])
        rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    table_csv = args.out_dir / "repro_probe_table.csv"
    with table_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    latent_plot = make_plot_latent(rows, deltas=deltas, out_path=args.out_dir / "latent_metrics_by_seed.png")
    probe_plot = make_plot_probe(rows, deltas=deltas, out_path=args.out_dir / "probe_metrics_by_seed.png")
    val_plot = make_plot_val(rows, out_path=args.out_dir / "val_repro_by_seed.png")

    aggregate: dict[str, Any] = {
        "n_runs": len(rows),
        "all_stage_pass": all(bool(r["stage_pass"]) for r in rows),
        "best_val_loss_total": stats([float(r["best_val_loss_total"]) for r in rows]),
    }
    for d in deltas:
        aggregate[f"latent_mse_d{d}"] = stats([float(r[f"latent_mse_d{d}"]) for r in rows])
        aggregate[f"latent_cos_d{d}"] = stats([float(r[f"latent_cos_d{d}"]) for r in rows])
        aggregate[f"probe_r2_d{d}"] = stats([float(r[f"probe_r2_d{d}"]) for r in rows])
        aggregate[f"probe_rmse_d{d}"] = stats([float(r[f"probe_rmse_d{d}"]) for r in rows])
        aggregate[f"probe_baseline_yawt_r2_d{d}"] = stats(
            [float(r[f"probe_baseline_yawt_r2_d{d}"]) for r in rows]
        )

    summary = {
        "runs": rows,
        "aggregate": aggregate,
        "artifacts": {
            "repro_probe_table_csv": str(table_csv.resolve()),
            "latent_metrics_by_seed_png": latent_plot,
            "probe_metrics_by_seed_png": probe_plot,
            "val_repro_by_seed_png": val_plot,
        },
    }
    summary_json = args.out_dir / "repro_probe_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_lines: list[str] = []
    md_lines.append("# J3 Reproducibility + Delta Probe Summary")
    md_lines.append("")
    md_lines.append(f"- Runs: `{len(rows)}`")
    md_lines.append(f"- All stage_pass: `{aggregate['all_stage_pass']}`")
    md_lines.append("")
    md_lines.append("## Aggregate")
    md_lines.append(
        f"- best_val_loss_total mean+/-std: `{aggregate['best_val_loss_total']['mean']:.6f} +/- {aggregate['best_val_loss_total']['std']:.6f}`"
    )
    for d in deltas:
        md_lines.append(
            f"- delta={d} latent mse mean+/-std: `{aggregate[f'latent_mse_d{d}']['mean']:.6f} +/- {aggregate[f'latent_mse_d{d}']['std']:.6f}`"
        )
        md_lines.append(
            f"- delta={d} latent cos mean+/-std: `{aggregate[f'latent_cos_d{d}']['mean']:.6f} +/- {aggregate[f'latent_cos_d{d}']['std']:.6f}`"
        )
        md_lines.append(
            f"- delta={d} probe R2 mean+/-std: `{aggregate[f'probe_r2_d{d}']['mean']:.6f} +/- {aggregate[f'probe_r2_d{d}']['std']:.6f}`"
        )
        md_lines.append(
            f"- delta={d} probe RMSE mean+/-std: `{aggregate[f'probe_rmse_d{d}']['mean']:.6f} +/- {aggregate[f'probe_rmse_d{d}']['std']:.6f}`"
        )
    md_lines.append("")
    md_lines.append("## Artifacts")
    md_lines.append(f"- `{table_csv.resolve()}`")
    md_lines.append(f"- `{latent_plot}`")
    md_lines.append(f"- `{probe_plot}`")
    md_lines.append(f"- `{val_plot}`")
    md_lines.append(f"- `{summary_json.resolve()}`")
    summary_md = args.out_dir / "repro_probe_summary.md"
    summary_md.write_text("\n".join(md_lines), encoding="utf-8")

    print("J3 reproducibility/probe summary complete.")
    print(f"  table_csv={table_csv}")
    print(f"  summary_json={summary_json}")
    print(f"  summary_md={summary_md}")


if __name__ == "__main__":
    main()

