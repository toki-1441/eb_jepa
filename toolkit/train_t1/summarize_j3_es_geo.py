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
        description="Summarize Stage J3 (early-stop) reproducibility + geo probe metrics."
    )
    parser.add_argument(
        "--run-dirs",
        type=str,
        default=(
            "runs/jepa_j3_mix_d35_es_seed42,"
            "runs/jepa_j3_mix_d35_es_seed123,"
            "runs/jepa_j3_mix_d35_es_seed777,"
            "runs/jepa_j3_mix_d35_es_seed2026,"
            "runs/jepa_j3_mix_d35_es_seed3407"
        ),
    )
    parser.add_argument(
        "--run-labels",
        type=str,
        default="seed42,seed123,seed777,seed2026,seed3407",
    )
    parser.add_argument("--deltas", type=str, default="3,5")
    parser.add_argument("--targets", type=str, default="curvature,lateral_offset")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/j3_es_geo_summary"))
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


def load_best_val(run_dir: Path) -> dict[str, float]:
    path = run_dir / "metrics_val.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))
    if not rows:
        raise RuntimeError(f"No rows in {path}")
    best = min(rows, key=lambda r: float(r["loss_total"]))
    return {
        "best_epoch_csv": float(best["epoch"]),
        "best_val_loss_total": float(best["loss_total"]),
        "best_val_loss_pred": float(best["loss_pred"]),
    }


def stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "cv": float(np.std(arr) / (np.mean(arr) + 1e-12)),
    }


def make_latent_plot(rows: list[dict[str, Any]], deltas: list[int], out_path: Path) -> str:
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))
    w = 0.35
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    for i, d in enumerate(deltas):
        mse = [float(r[f"latent_mse_d{d}"]) for r in rows]
        cos = [float(r[f"latent_cos_d{d}"]) for r in rows]
        off = (i - (len(deltas) - 1) / 2) * w
        ax1.bar(x + off, mse, width=w, label=f"delta={d}")
        ax2.bar(x + off, cos, width=w, label=f"delta={d}")
    for ax in [ax1, ax2]:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    ax1.set_title("Test Latent MSE by Seed")
    ax2.set_title("Test Latent Cosine by Seed")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return str(out_path.resolve())


def make_probe_r2_plot(
    rows: list[dict[str, Any]],
    deltas: list[int],
    targets: list[str],
    out_path: Path,
) -> str:
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))
    ncols = len(targets)
    fig = plt.figure(figsize=(6.2 * ncols, 5))
    for i, target in enumerate(targets):
        ax = fig.add_subplot(1, ncols, i + 1)
        w = 0.35
        for j, d in enumerate(deltas):
            vals = [float(r[f"{target}_r2_d{d}"]) for r in rows]
            off = (j - (len(deltas) - 1) / 2) * w
            ax.bar(x + off, vals, width=w, label=f"delta={d}")
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.4)
        ax.set_title(f"Probe R2: {target}")
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return str(out_path.resolve())


def make_earlystop_plot(rows: list[dict[str, Any]], out_path: Path) -> str:
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))
    best_epoch = [float(r["best_epoch"]) for r in rows]
    epochs_ran = [float(r["epochs_ran"]) for r in rows]
    best_val = [float(r["best_val_loss_total"]) for r in rows]
    fig = plt.figure(figsize=(12, 4.8))
    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)
    ax1.bar(x, best_epoch, color="#1f77b4")
    ax1.set_title("Best Epoch")
    ax2.bar(x, epochs_ran, color="#ff7f0e")
    ax2.set_title("Epochs Ran")
    ax3.bar(x, best_val, color="#2ca02c")
    ax3.set_title("Best Val Loss")
    for ax in [ax1, ax2, ax3]:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return str(out_path.resolve())


def main() -> None:
    args = parse_args()
    run_dirs = [Path(x) for x in parse_list(args.run_dirs)]
    labels = parse_list(args.run_labels)
    deltas = parse_int_list(args.deltas)
    targets = parse_list(args.targets)
    if len(run_dirs) != len(labels):
        raise ValueError("--run-dirs and --run-labels length mismatch.")

    rows: list[dict[str, Any]] = []
    for run_dir, label in zip(run_dirs, labels):
        stage = load_json(run_dir / "stage_j1_report.json")
        train_summary = load_json(run_dir / "train_summary.json")
        eval_summary = load_json(run_dir / "eval_test" / "eval_summary.json")
        best_val = load_best_val(run_dir)

        row: dict[str, Any] = {
            "label": label,
            "run_dir": str(run_dir.resolve()),
            "stage_pass": bool(stage.get("stage_j1_pass", False)),
            "std_min_tail_min_raw": float(stage["metrics"]["std_min_tail_min_raw"]),
            "cos_p95_tail_mean": float(stage["metrics"]["cos_p95_tail_mean"]),
            "best_epoch": float(train_summary.get("best_epoch", best_val["best_epoch_csv"])),
            "epochs_ran": float(train_summary.get("epochs_ran", np.nan)),
            "best_val_loss_total": float(best_val["best_val_loss_total"]),
            "best_val_loss_pred": float(best_val["best_val_loss_pred"]),
        }
        for d in deltas:
            per = eval_summary["per_delta"][str(d)]
            row[f"latent_mse_d{d}"] = float(per["mean_mse_zhat_vs_target"])
            row[f"latent_cos_d{d}"] = float(per["mean_cos_zhat_vs_target"])

        for target in targets:
            for d in deltas:
                probe = load_json(run_dir / f"probe_{target}_d{d}" / "probe_summary.json")
                m = probe["metrics_probe"]["test"]
                row[f"{target}_r2_d{d}"] = float(m["r2"])
                row[f"{target}_rmse_d{d}"] = float(m["rmse"])
                row[f"{target}_pearson_d{d}"] = float(m["pearson"])
        rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    table_csv = args.out_dir / "j3_es_geo_table.csv"
    with table_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    latent_png = make_latent_plot(rows, deltas=deltas, out_path=args.out_dir / "latent_metrics_by_seed.png")
    r2_png = make_probe_r2_plot(
        rows,
        deltas=deltas,
        targets=targets,
        out_path=args.out_dir / "probe_geo_r2_by_seed.png",
    )
    early_png = make_earlystop_plot(rows, out_path=args.out_dir / "earlystop_by_seed.png")

    agg: dict[str, Any] = {
        "n_runs": len(rows),
        "all_stage_pass": all(bool(r["stage_pass"]) for r in rows),
        "best_val_loss_total": stats([float(r["best_val_loss_total"]) for r in rows]),
        "std_min_tail_min_raw": stats([float(r["std_min_tail_min_raw"]) for r in rows]),
        "cos_p95_tail_mean": stats([float(r["cos_p95_tail_mean"]) for r in rows]),
    }
    for d in deltas:
        agg[f"latent_mse_d{d}"] = stats([float(r[f"latent_mse_d{d}"]) for r in rows])
        agg[f"latent_cos_d{d}"] = stats([float(r[f"latent_cos_d{d}"]) for r in rows])
    for target in targets:
        for d in deltas:
            agg[f"{target}_r2_d{d}"] = stats([float(r[f"{target}_r2_d{d}"]) for r in rows])
            agg[f"{target}_rmse_d{d}"] = stats([float(r[f"{target}_rmse_d{d}"]) for r in rows])

    summary = {
        "runs": rows,
        "aggregate": agg,
        "artifacts": {
            "table_csv": str(table_csv.resolve()),
            "latent_metrics_by_seed_png": latent_png,
            "probe_geo_r2_by_seed_png": r2_png,
            "earlystop_by_seed_png": early_png,
        },
    }
    summary_json = args.out_dir / "j3_es_geo_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md: list[str] = []
    md.append("# J3 Early-Stop Repro + Geo Probe Summary")
    md.append("")
    md.append(f"- Runs: `{len(rows)}`")
    md.append(f"- All stage_pass: `{agg['all_stage_pass']}`")
    md.append("")
    md.append("## Aggregate")
    md.append(
        f"- best_val_loss_total mean+/-std: `{agg['best_val_loss_total']['mean']:.6f} +/- {agg['best_val_loss_total']['std']:.6f}`"
    )
    for d in deltas:
        md.append(
            f"- delta={d} latent mse mean+/-std: `{agg[f'latent_mse_d{d}']['mean']:.6f} +/- {agg[f'latent_mse_d{d}']['std']:.6f}`"
        )
        md.append(
            f"- delta={d} latent cos mean+/-std: `{agg[f'latent_cos_d{d}']['mean']:.6f} +/- {agg[f'latent_cos_d{d}']['std']:.6f}`"
        )
    for target in targets:
        for d in deltas:
            md.append(
                f"- {target} delta={d} R2 mean+/-std: `{agg[f'{target}_r2_d{d}']['mean']:.6f} +/- {agg[f'{target}_r2_d{d}']['std']:.6f}`"
            )
            md.append(
                f"- {target} delta={d} RMSE mean+/-std: `{agg[f'{target}_rmse_d{d}']['mean']:.6f} +/- {agg[f'{target}_rmse_d{d}']['std']:.6f}`"
            )
    md.append("")
    md.append("## Artifacts")
    md.append(f"- `{table_csv.resolve()}`")
    md.append(f"- `{latent_png}`")
    md.append(f"- `{r2_png}`")
    md.append(f"- `{early_png}`")
    md.append(f"- `{summary_json.resolve()}`")
    (args.out_dir / "j3_es_geo_summary.md").write_text("\n".join(md), encoding="utf-8")

    print("J3 early-stop geo summary complete.")
    print(f"  out_dir={args.out_dir}")
    print(f"  table={table_csv}")
    print(f"  summary={summary_json}")


if __name__ == "__main__":
    main()
