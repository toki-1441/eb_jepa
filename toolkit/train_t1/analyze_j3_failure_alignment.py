from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze Stage J3 failure samples by matching high latent-MSE and high probe error "
            "against qualitative panel selections."
        )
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
    parser.add_argument("--data-dirs", type=str, default="data/extracted_j3_d3,data/extracted_j3_d5")
    parser.add_argument("--split-dirs", type=str, default="data/splits/j3_d3,data/splits/j3_d5")
    parser.add_argument("--deltas", type=str, default="3,5")
    parser.add_argument("--targets", type=str, default="curvature,lateral_offset")
    parser.add_argument("--latent-q", type=float, default=0.8)
    parser.add_argument("--probe-q", type=float, default=0.8)
    parser.add_argument(
        "--low-r2-q",
        type=float,
        default=0.5,
        help="Quantile over runs to define low-R2 setting per target/delta.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/j3_failure_alignment"))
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


def descriptor_from_npz(sample_path: Path) -> dict[str, float]:
    with np.load(sample_path) as npz:
        ego_hist = np.asarray(npz["ego_hist"], dtype=np.float32)
        ego_t1 = np.asarray(npz["ego_t1"], dtype=np.float32)
        scan_hist = np.asarray(npz["scan_hist"], dtype=np.float32)
        scan_t1 = np.asarray(npz["scan_t1"], dtype=np.float32)
        scan_mask_hist = np.asarray(npz["scan_mask_hist"], dtype=np.float32)
        scan_mask_t1 = np.asarray(npz["scan_mask_t1"], dtype=np.float32)
        img_hist = np.asarray(npz["img_hist"], dtype=np.float32)
        img_t1 = np.asarray(npz["img_t1"], dtype=np.float32)

        yaw_t = float(ego_hist[-1, 0]) if ego_hist.shape[1] >= 1 else float("nan")
        yaw_t1 = float(ego_t1[0]) if ego_t1.shape[0] >= 1 else float("nan")
        yaw_delta_abs = abs(yaw_t1 - yaw_t) if np.isfinite(yaw_t) and np.isfinite(yaw_t1) else float("nan")

        if ego_hist.shape[1] >= 3:
            acc_norm_t = float(np.linalg.norm(ego_hist[-1, 1:3]))
        elif ego_hist.shape[1] >= 2:
            acc_norm_t = float(abs(ego_hist[-1, 1]))
        else:
            acc_norm_t = float("nan")

        scan_t = scan_hist[-1]
        mask_t = scan_mask_hist[-1]
        scan_invalid_t = float(np.mean(mask_t < 0.5))
        scan_invalid_t1 = float(np.mean(scan_mask_t1 < 0.5))
        scan_l1_change = float(np.mean(np.abs(scan_t1 - scan_t)))
        scan_min_t = float(np.min(scan_t))
        scan_min_t1 = float(np.min(scan_t1))

        img_mean_t = float(np.mean(img_hist[-1]))
        img_mean_t1 = float(np.mean(img_t1))
        img_abs_change = float(abs(img_mean_t1 - img_mean_t))

        return {
            "yaw_t": yaw_t,
            "yaw_t1": yaw_t1,
            "yaw_delta_abs": yaw_delta_abs,
            "acc_norm_t": acc_norm_t,
            "scan_invalid_t": scan_invalid_t,
            "scan_invalid_t1": scan_invalid_t1,
            "scan_l1_change": scan_l1_change,
            "scan_min_t": scan_min_t,
            "scan_min_t1": scan_min_t1,
            "img_mean_t": img_mean_t,
            "img_mean_t1": img_mean_t1,
            "img_abs_change": img_abs_change,
        }


def build_delta_baselines(
    data_dirs: dict[int, Path],
    split_dirs: dict[int, Path],
    deltas: list[int],
) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    for d in deltas:
        rows = list(csv.DictReader((split_dirs[d] / "test.csv").open("r", encoding="utf-8", newline="")))
        if not rows:
            raise RuntimeError(f"No test rows for delta={d}")
        vals: dict[str, list[float]] = {
            "yaw_delta_abs": [],
            "scan_l1_change": [],
            "scan_invalid_t1": [],
            "scan_min_t1": [],
            "img_abs_change": [],
        }
        for row in rows:
            desc = descriptor_from_npz(data_dirs[d] / row["sample_file"])
            for k in vals.keys():
                vals[k].append(float(desc[k]))
        out[d] = {
            "yaw_delta_abs_p80": float(np.nanquantile(np.asarray(vals["yaw_delta_abs"], dtype=np.float64), 0.8)),
            "scan_l1_change_p80": float(np.nanquantile(np.asarray(vals["scan_l1_change"], dtype=np.float64), 0.8)),
            "scan_invalid_t1_p80": float(np.nanquantile(np.asarray(vals["scan_invalid_t1"], dtype=np.float64), 0.8)),
            "scan_min_t1_p20": float(np.nanquantile(np.asarray(vals["scan_min_t1"], dtype=np.float64), 0.2)),
            "img_abs_change_p80": float(np.nanquantile(np.asarray(vals["img_abs_change"], dtype=np.float64), 0.8)),
        }
    return out


def infer_cause(row: pd.Series, delta_baseline: dict[str, float]) -> tuple[str, str]:
    tags: list[str] = []
    if float(row["yaw_delta_abs"]) >= delta_baseline["yaw_delta_abs_p80"]:
        tags.append("high_yaw_change")
    if float(row["scan_l1_change"]) >= delta_baseline["scan_l1_change_p80"]:
        tags.append("high_scan_change")
    if float(row["scan_invalid_t1"]) >= delta_baseline["scan_invalid_t1_p80"]:
        tags.append("high_scan_invalid")
    if float(row["scan_min_t1"]) <= delta_baseline["scan_min_t1_p20"]:
        tags.append("close_obstacle")
    if float(row["img_abs_change"]) >= delta_baseline["img_abs_change_p80"]:
        tags.append("high_image_change")

    if "high_yaw_change" in tags and ("high_scan_change" in tags or int(row["delta"]) >= 5):
        hint = "long_horizon_turn_dynamics"
    elif "close_obstacle" in tags and "high_scan_change" in tags:
        hint = "near_wall_geometry_shift"
    elif "high_image_change" in tags and "high_scan_change" not in tags:
        hint = "appearance_shift"
    elif "high_scan_invalid" in tags:
        hint = "lidar_validity_degradation"
    else:
        hint = "mixed_small_errors_or_centerline_noise"
    return ",".join(tags), hint


def make_heatmap(core_df: pd.DataFrame, run_labels: list[str], out_path: Path) -> str | None:
    if core_df.empty:
        return None
    qdf = core_df[core_df["is_qualitative_selected"] == 1].copy()
    if qdf.empty:
        return None
    row_ids = sorted(int(x) for x in qdf["qual_row_index"].dropna().unique().tolist())
    if not row_ids:
        return None
    mat = np.zeros((len(row_ids), len(run_labels)), dtype=np.int64)
    for i, rid in enumerate(row_ids):
        for j, label in enumerate(run_labels):
            val = qdf[(qdf["qual_row_index"] == rid) & (qdf["run_label"] == label)].shape[0]
            mat[i, j] = int(val)

    fig = plt.figure(figsize=(1.5 + len(run_labels) * 1.6, 2.0 + len(row_ids) * 0.8))
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(mat, aspect="auto", cmap="Reds")
    ax.set_xticks(np.arange(len(run_labels)), run_labels)
    ax.set_yticks(np.arange(len(row_ids)), [f"row{rid}" for rid in row_ids])
    ax.set_title("High-MSE x High-Error Matches on Qualitative Rows")
    ax.set_xlabel("run")
    ax.set_ylabel("qualitative row index")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.85, label="event count")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return str(out_path.resolve())


def make_r2_plot(r2_df: pd.DataFrame, targets: list[str], deltas: list[int], out_path: Path) -> str:
    labels = r2_df["run_label"].tolist()
    x = np.arange(len(labels))
    fig = plt.figure(figsize=(6.2 * len(targets), 4.8))
    for i, target in enumerate(targets):
        ax = fig.add_subplot(1, len(targets), i + 1)
        w = 0.35
        for j, d in enumerate(deltas):
            vals = r2_df[f"{target}_r2_d{d}"].to_numpy(dtype=np.float64)
            off = (j - (len(deltas) - 1) / 2) * w
            ax.bar(x + off, vals, width=w, label=f"delta={d}")
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.4)
        ax.set_xticks(x, labels)
        ax.set_title(f"Probe Test R2 ({target})")
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return str(out_path.resolve())


def main() -> None:
    args = parse_args()
    run_dirs = [Path(x) for x in parse_list(args.run_dirs)]
    run_labels = parse_list(args.run_labels)
    deltas = parse_int_list(args.deltas)
    targets = parse_list(args.targets)
    data_dir_list = [Path(x) for x in parse_list(args.data_dirs)]
    split_dir_list = [Path(x) for x in parse_list(args.split_dirs)]

    if len(run_dirs) != len(run_labels):
        raise ValueError("--run-dirs and --run-labels length mismatch.")
    if not (len(data_dir_list) == len(split_dir_list) == len(deltas)):
        raise ValueError("--data-dirs, --split-dirs, --deltas length mismatch.")

    data_dirs = {d: p for d, p in zip(deltas, data_dir_list)}
    split_dirs = {d: p for d, p in zip(deltas, split_dir_list)}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    delta_baselines = build_delta_baselines(data_dirs=data_dirs, split_dirs=split_dirs, deltas=deltas)

    # Collect run-level R2 for low-R2 gating
    r2_rows: list[dict[str, Any]] = []
    for run_dir, label in zip(run_dirs, run_labels):
        rr: dict[str, Any] = {"run_label": label, "run_dir": str(run_dir.resolve())}
        for target in targets:
            for d in deltas:
                summary = load_json(run_dir / f"probe_{target}_d{d}" / "probe_summary.json")
                rr[f"{target}_r2_d{d}"] = float(summary["metrics_probe"]["test"]["r2"])
        r2_rows.append(rr)
    r2_df = pd.DataFrame(r2_rows)

    low_r2_thr: dict[tuple[str, int], float] = {}
    for target in targets:
        for d in deltas:
            col = f"{target}_r2_d{d}"
            low_r2_thr[(target, d)] = float(np.quantile(r2_df[col].to_numpy(dtype=np.float64), args.low_r2_q))

    rows_out: list[dict[str, Any]] = []
    for run_dir, label in zip(run_dirs, run_labels):
        eval_df = pd.read_csv(run_dir / "eval_test" / "predictions_test_mixed.csv")
        qual_df = pd.read_csv(run_dir / "eval_test" / "test_qualitative_selection.csv")
        qual_by_stamp = {int(r["stamp_t_ns"]): r for _, r in qual_df.iterrows()}

        latent_thr_by_delta: dict[int, float] = {}
        for d in deltas:
            vals = eval_df.loc[eval_df["delta"] == d, "mse_zhat_vs_target"].to_numpy(dtype=np.float64)
            latent_thr_by_delta[d] = float(np.quantile(vals, args.latent_q))

        for target in targets:
            for d in deltas:
                probe_summary = load_json(run_dir / f"probe_{target}_d{d}" / "probe_summary.json")
                probe_df = pd.read_csv(run_dir / f"probe_{target}_d{d}" / "predictions_test.csv")
                err_col = f"{target}_pred_minus_true"
                true_col = f"{target}_true"
                pred_col = f"{target}_pred"
                probe_df["probe_abs_error"] = probe_df[err_col].abs()
                probe_thr = float(np.quantile(probe_df["probe_abs_error"].to_numpy(dtype=np.float64), args.probe_q))

                merged = probe_df.merge(
                    eval_df[eval_df["delta"] == d][
                        ["stamp_t_ns", "mse_zhat_vs_target", "cos_zhat_vs_target", "sample_file"]
                    ].rename(columns={"sample_file": "eval_sample_file"}),
                    on="stamp_t_ns",
                    how="inner",
                )
                if merged.empty:
                    continue

                for _, row in merged.iterrows():
                    stamp_t_ns = int(row["stamp_t_ns"])
                    is_high_mse = int(float(row["mse_zhat_vs_target"]) >= latent_thr_by_delta[d])
                    is_high_probe = int(float(row["probe_abs_error"]) >= probe_thr)
                    q = qual_by_stamp.get(stamp_t_ns)
                    is_qual = int(q is not None)
                    qual_row = int(q["row_index"]) if q is not None else -1
                    qual_file_d3 = str(q["sample_file_d3"]) if q is not None else ""
                    qual_file_d5 = str(q["sample_file_d5"]) if q is not None else ""
                    sample_file = str(row["sample_file"])
                    desc = descriptor_from_npz(data_dirs[d] / sample_file)

                    out = {
                        "run_label": label,
                        "run_dir": str(run_dir.resolve()),
                        "target": target,
                        "delta": int(d),
                        "stamp_t_ns": stamp_t_ns,
                        "sample_file": sample_file,
                        "mse_zhat_vs_target": float(row["mse_zhat_vs_target"]),
                        "cos_zhat_vs_target": float(row["cos_zhat_vs_target"]),
                        "probe_true": float(row[true_col]),
                        "probe_pred": float(row[pred_col]),
                        "probe_signed_error": float(row[err_col]),
                        "probe_abs_error": float(row["probe_abs_error"]),
                        "probe_r2_test": float(probe_summary["metrics_probe"]["test"]["r2"]),
                        "low_r2_threshold": float(low_r2_thr[(target, d)]),
                        "is_low_r2_setting": int(
                            float(probe_summary["metrics_probe"]["test"]["r2"]) <= low_r2_thr[(target, d)]
                        ),
                        "latent_high_threshold_q": float(args.latent_q),
                        "latent_high_threshold_value": float(latent_thr_by_delta[d]),
                        "probe_high_threshold_q": float(args.probe_q),
                        "probe_high_threshold_value": float(probe_thr),
                        "is_high_mse": is_high_mse,
                        "is_high_probe_error": is_high_probe,
                        "is_qualitative_selected": is_qual,
                        "qual_row_index": qual_row,
                        "qual_sample_file_d3": qual_file_d3,
                        "qual_sample_file_d5": qual_file_d5,
                    }
                    out.update(desc)
                    rows_out.append(out)

    full_df = pd.DataFrame(rows_out)
    if full_df.empty:
        raise RuntimeError("No merged rows for failure analysis.")

    for d in deltas:
        db = delta_baselines[d]
        mask = full_df["delta"] == d
        if not mask.any():
            continue
        sub = full_df.loc[mask].copy()
        tags: list[str] = []
        hints: list[str] = []
        for _, r in sub.iterrows():
            t, h = infer_cause(r, db)
            tags.append(t)
            hints.append(h)
        full_df.loc[mask, "cause_tags"] = tags
        full_df.loc[mask, "cause_hint"] = hints

    core_df = full_df[
        (full_df["is_high_mse"] == 1)
        & (full_df["is_high_probe_error"] == 1)
        & (full_df["is_low_r2_setting"] == 1)
    ].copy()
    qual_core_df = core_df[core_df["is_qualitative_selected"] == 1].copy()

    full_csv = args.out_dir / "failure_alignment_full.csv"
    core_csv = args.out_dir / "failure_alignment_core_lowr2.csv"
    qual_csv = args.out_dir / "failure_alignment_qualitative_matches.csv"
    full_df.to_csv(full_csv, index=False)
    core_df.to_csv(core_csv, index=False)
    qual_core_df.to_csv(qual_csv, index=False)

    # Recurrent failures
    if core_df.empty:
        recur_df = pd.DataFrame(
            columns=["stamp_t_ns", "target", "delta", "run_count", "event_count", "run_labels", "qual_row_indices"]
        )
    else:
        g = core_df.groupby(["stamp_t_ns", "target", "delta"], dropna=False)
        recur_df = g.agg(
            run_count=("run_label", lambda s: int(len(set(s.tolist())))),
            event_count=("run_label", "count"),
            run_labels=("run_label", lambda s: ",".join(sorted(set(s.tolist())))),
            qual_row_indices=("qual_row_index", lambda s: ",".join(sorted({str(int(x)) for x in s if int(x) >= 0}))),
        ).reset_index()
        recur_df = recur_df.sort_values(["run_count", "event_count"], ascending=[False, False])
    recur_csv = args.out_dir / "failure_recurrent_cases.csv"
    recur_df.to_csv(recur_csv, index=False)

    heatmap_png = make_heatmap(core_df, run_labels=run_labels, out_path=args.out_dir / "qualitative_failure_heatmap.png")
    r2_png = make_r2_plot(r2_df, targets=targets, deltas=deltas, out_path=args.out_dir / "probe_r2_overview.png")

    # Cause distribution (core only)
    cause_counts: dict[str, int] = {}
    tag_counts: dict[str, int] = {}
    if not core_df.empty:
        for c in core_df["cause_hint"].astype(str).tolist():
            cause_counts[c] = cause_counts.get(c, 0) + 1
        for t in core_df["cause_tags"].astype(str).tolist():
            for tok in [x for x in t.split(",") if x]:
                tag_counts[tok] = tag_counts.get(tok, 0) + 1

    per_target_delta: list[dict[str, Any]] = []
    for target in targets:
        for d in deltas:
            sub = core_df[(core_df["target"] == target) & (core_df["delta"] == d)]
            per_target_delta.append(
                {
                    "target": target,
                    "delta": d,
                    "count_core_failures": int(sub.shape[0]),
                    "count_qualitative_matches": int(sub[sub["is_qualitative_selected"] == 1].shape[0]),
                    "r2_threshold_low": float(low_r2_thr[(target, d)]),
                    "r2_values_by_run": {
                        row["run_label"]: float(row[f"{target}_r2_d{d}"]) for _, row in r2_df.iterrows()
                    },
                }
            )

    summary: dict[str, Any] = {
        "config": {
            "run_dirs": [str(p.resolve()) for p in run_dirs],
            "run_labels": run_labels,
            "deltas": deltas,
            "targets": targets,
            "latent_q": float(args.latent_q),
            "probe_q": float(args.probe_q),
            "low_r2_q": float(args.low_r2_q),
        },
        "delta_baselines": delta_baselines,
        "low_r2_thresholds": {f"{t}_d{d}": float(v) for (t, d), v in low_r2_thr.items()},
        "counts": {
            "rows_full": int(full_df.shape[0]),
            "rows_core_lowr2": int(core_df.shape[0]),
            "rows_core_qualitative": int(qual_core_df.shape[0]),
        },
        "per_target_delta": per_target_delta,
        "cause_hint_counts_core": cause_counts,
        "cause_tag_counts_core": tag_counts,
        "artifacts": {
            "failure_alignment_full_csv": str(full_csv.resolve()),
            "failure_alignment_core_lowr2_csv": str(core_csv.resolve()),
            "failure_alignment_qualitative_matches_csv": str(qual_csv.resolve()),
            "failure_recurrent_cases_csv": str(recur_csv.resolve()),
            "probe_r2_overview_png": r2_png,
            "qualitative_failure_heatmap_png": heatmap_png,
        },
    }
    summary_json = args.out_dir / "failure_alignment_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md: list[str] = []
    md.append("# J3 Failure Alignment Report")
    md.append("")
    md.append("## Setup")
    md.append(f"- runs: `{len(run_dirs)}`")
    md.append(f"- high latent MSE quantile: `{args.latent_q}`")
    md.append(f"- high probe error quantile: `{args.probe_q}`")
    md.append(f"- low-R2 quantile over seeds: `{args.low_r2_q}`")
    md.append("")
    md.append("## Counts")
    md.append(f"- full rows analyzed: `{full_df.shape[0]}`")
    md.append(f"- core failures (high MSE + high probe error + low-R2 setting): `{core_df.shape[0]}`")
    md.append(f"- core failures matched to qualitative rows: `{qual_core_df.shape[0]}`")
    md.append("")
    md.append("## Low-R2 thresholds")
    for target in targets:
        for d in deltas:
            md.append(f"- {target} delta={d}: `{low_r2_thr[(target, d)]:.6f}`")
    md.append("")
    md.append("## Recurrent Core Cases")
    if recur_df.empty:
        md.append("- none")
    else:
        top = recur_df.head(12)
        for _, r in top.iterrows():
            md.append(
                f"- stamp `{int(r['stamp_t_ns'])}` target `{r['target']}` delta `{int(r['delta'])}` "
                f"run_count `{int(r['run_count'])}` qual_rows `{r['qual_row_indices']}`"
            )
    md.append("")
    md.append("## Cause Breakdown (Core)")
    if not cause_counts:
        md.append("- none")
    else:
        for k, v in sorted(cause_counts.items(), key=lambda kv: kv[1], reverse=True):
            md.append(f"- {k}: `{v}`")
    md.append("")
    md.append("## Artifacts")
    md.append(f"- `{full_csv.resolve()}`")
    md.append(f"- `{core_csv.resolve()}`")
    md.append(f"- `{qual_csv.resolve()}`")
    md.append(f"- `{recur_csv.resolve()}`")
    md.append(f"- `{r2_png}`")
    if heatmap_png is not None:
        md.append(f"- `{heatmap_png}`")
    md.append(f"- `{summary_json.resolve()}`")
    (args.out_dir / "failure_alignment_report.md").write_text("\n".join(md), encoding="utf-8")

    print("J3 failure alignment analysis complete.")
    print(f"  out_dir={args.out_dir}")
    print(f"  core_failures={core_df.shape[0]}")
    print(f"  core_qualitative_matches={qual_core_df.shape[0]}")


if __name__ == "__main__":
    main()
