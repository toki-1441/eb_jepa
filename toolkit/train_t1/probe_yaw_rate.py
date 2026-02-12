from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

try:
    from toolkit.train_t1.train_jepa_t1 import MultiModalEncoder
except ImportError:
    from train_jepa_t1 import MultiModalEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen-encoder probe for yaw_rate(t+1)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits/t1"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/jepa_t1_stage_j1_lam03_cos/best.pt"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/jepa_t1_stage_j1_lam03_cos/probe_yaw_rate"),
    )
    parser.add_argument("--probe-type", choices=["linear", "mlp"], default="linear")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-feature-standardize", dest="feature_standardize", action="store_false")
    parser.add_argument("--no-target-standardize", dest="target_standardize", action="store_false")
    parser.set_defaults(feature_standardize=True, target_standardize=True)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def choose_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing split csv: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows in {path}")
    return rows


class YawProbeNpzDataset(Dataset):
    def __init__(self, data_dir: Path, rows: list[dict[str, str]]) -> None:
        self.data_dir = data_dir
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        sample_path = self.data_dir / row["sample_file"]
        with np.load(sample_path) as npz:
            item = {
                "sample_file": row["sample_file"],
                "stamp_t_ns": int(row["stamp_t_ns"]),
                "img_hist": torch.from_numpy(npz["img_hist"].astype(np.float32)),
                "scan_hist": torch.from_numpy(npz["scan_hist"].astype(np.float32)),
                "scan_mask_hist": torch.from_numpy(npz["scan_mask_hist"].astype(np.float32)),
                "ego_hist": torch.from_numpy(npz["ego_hist"].astype(np.float32)),
                "ego_t1": torch.from_numpy(npz["ego_t1"].astype(np.float32)),
            }
        return item


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    out["sample_file"] = [x["sample_file"] for x in batch]
    out["stamp_t_ns"] = torch.tensor([x["stamp_t_ns"] for x in batch], dtype=torch.int64)
    for k in ["img_hist", "scan_hist", "scan_mask_hist", "ego_hist", "ego_t1"]:
        out[k] = torch.stack([x[k] for x in batch], dim=0)
    return out


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {
        "sample_file": batch["sample_file"],
        "stamp_t_ns": batch["stamp_t_ns"],
    }
    for k in ["img_hist", "scan_hist", "scan_mask_hist", "ego_hist", "ego_t1"]:
        out[k] = batch[k].to(device, non_blocking=True)
    return out


@dataclass
class SplitFeatures:
    sample_file: list[str]
    stamp_t_ns: np.ndarray
    z: np.ndarray
    y: np.ndarray
    yaw_t_baseline: np.ndarray


def extract_features(
    encoder: MultiModalEncoder,
    data_dir: Path,
    rows: list[dict[str, str]],
    device: torch.device,
    batch_size: int,
    use_modality_flags: bool,
) -> SplitFeatures:
    ds = YawProbeNpzDataset(data_dir, rows)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=False,
    )
    sample_files: list[str] = []
    stamps: list[int] = []
    z_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    y_t_list: list[np.ndarray] = []

    encoder.eval()
    with torch.no_grad():
        for batch in loader:
            b = to_device(batch, device)
            modality_flags = None
            if use_modality_flags:
                modality_flags = torch.zeros(
                    (int(b["img_hist"].shape[0]), 3),
                    device=device,
                    dtype=b["img_hist"].dtype,
                )
            z = encoder(
                b["img_hist"],
                b["scan_hist"],
                b["scan_mask_hist"],
                b["ego_hist"],
                modality_flags=modality_flags,
            )
            y = b["ego_t1"][:, 0]  # yaw_rate at t+1
            y_t = b["ego_hist"][:, -1, 0]  # naive baseline: yaw_rate at t

            sample_files.extend(batch["sample_file"])
            stamps.extend(batch["stamp_t_ns"].tolist())
            z_list.append(z.detach().cpu().numpy())
            y_list.append(y.detach().cpu().numpy())
            y_t_list.append(y_t.detach().cpu().numpy())

    return SplitFeatures(
        sample_file=sample_files,
        stamp_t_ns=np.asarray(stamps, dtype=np.int64),
        z=np.concatenate(z_list, axis=0).astype(np.float32),
        y=np.concatenate(y_list, axis=0).astype(np.float32),
        yaw_t_baseline=np.concatenate(y_t_list, axis=0).astype(np.float32),
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(err**2))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    var = float(np.var(y_true))
    r2 = float(1.0 - mse / var) if var > 1e-12 else float("nan")
    if y_true.size > 1:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        corr = float("nan")
    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "pearson": corr,
    }


class ProbeRegressor(nn.Module):
    def __init__(self, in_dim: int, probe_type: str, hidden_dim: int) -> None:
        super().__init__()
        if probe_type == "linear":
            self.net = nn.Linear(in_dim, 1)
        elif probe_type == "mlp":
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.SiLU(inplace=True),
                nn.Linear(hidden_dim, 1),
            )
        else:
            raise ValueError(f"Unknown probe_type: {probe_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def to_tensor_dataset(z: np.ndarray, y: np.ndarray) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(z.astype(np.float32)),
        torch.from_numpy(y.astype(np.float32)),
    )


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / (std + 1e-8)


def make_plots(
    out_dir: Path,
    history: dict[str, list[float]],
    test_true: np.ndarray,
    test_pred: np.ndarray,
    test_stamp: np.ndarray,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)

    loss_curve = out_dir / "probe_loss_curve.png"
    scatter = out_dir / "probe_scatter_test.png"
    residual_hist = out_dir / "probe_residual_hist_test.png"
    timeseries = out_dir / "probe_timeseries_test.png"

    # Loss curve
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(history["epoch"], history["train_loss"], label="train_loss", linewidth=2.0)
    ax.plot(history["epoch"], history["val_loss"], label="val_loss", linewidth=2.0)
    ax.set_title("Yaw-Rate Probe Loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(loss_curve, dpi=170)
    plt.close(fig)

    # Scatter
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter(test_true, test_pred, s=14, alpha=0.65)
    lo = float(min(np.min(test_true), np.min(test_pred)))
    hi = float(max(np.max(test_true), np.max(test_pred)))
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2)
    ax.set_title("Yaw-Rate Probe: Test True vs Pred")
    ax.set_xlabel("true yaw_rate")
    ax.set_ylabel("pred yaw_rate")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(scatter, dpi=170)
    plt.close(fig)

    # Residual histogram
    resid = test_pred - test_true
    fig = plt.figure(figsize=(8, 4))
    ax = fig.add_subplot(1, 1, 1)
    ax.hist(resid, bins=40, alpha=0.8)
    ax.set_title("Yaw-Rate Probe: Test Residual Histogram")
    ax.set_xlabel("pred - true")
    ax.set_ylabel("count")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(residual_hist, dpi=170)
    plt.close(fig)

    # Time-series (sorted by stamp, first 120 points)
    order = np.argsort(test_stamp)
    t_true = test_true[order]
    t_pred = test_pred[order]
    n_show = min(120, t_true.shape[0])
    fig = plt.figure(figsize=(12, 4))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(np.arange(n_show), t_true[:n_show], label="true", linewidth=2.0)
    ax.plot(np.arange(n_show), t_pred[:n_show], label="pred", linewidth=2.0)
    ax.set_title("Yaw-Rate Probe: Test Sequence (first 120 by time)")
    ax.set_xlabel("sample index")
    ax.set_ylabel("yaw_rate")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(timeseries, dpi=170)
    plt.close(fig)

    return {
        "probe_loss_curve_png": str(loss_curve.resolve()),
        "probe_scatter_test_png": str(scatter.resolve()),
        "probe_residual_hist_test_png": str(residual_hist.resolve()),
        "probe_timeseries_test_png": str(timeseries.resolve()),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)

    train_rows = load_rows(args.split_dir / "train.csv")
    val_rows = load_rows(args.split_dir / "val.csv")
    test_rows = load_rows(args.split_dir / "test.csv")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    latent_dim = int(ckpt.get("args", {}).get("latent_dim", 256))
    use_modality_flags = bool(ckpt.get("args", {}).get("use_modality_flags", False))

    # infer ego dim
    probe_npz = np.load(args.data_dir / train_rows[0]["sample_file"])
    ego_dim = int(probe_npz["ego_hist"].shape[-1])
    probe_npz.close()

    encoder = MultiModalEncoder(
        ego_dim=ego_dim,
        latent_dim=latent_dim,
        use_modality_flags=use_modality_flags,
    ).to(device)
    encoder.load_state_dict(ckpt["online_encoder"])
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()

    print("Extracting frozen encoder features...")
    train_feat = extract_features(
        encoder,
        args.data_dir,
        train_rows,
        device=device,
        batch_size=args.feature_batch_size,
        use_modality_flags=use_modality_flags,
    )
    val_feat = extract_features(
        encoder,
        args.data_dir,
        val_rows,
        device=device,
        batch_size=args.feature_batch_size,
        use_modality_flags=use_modality_flags,
    )
    test_feat = extract_features(
        encoder,
        args.data_dir,
        test_rows,
        device=device,
        batch_size=args.feature_batch_size,
        use_modality_flags=use_modality_flags,
    )

    z_train = train_feat.z
    z_val = val_feat.z
    z_test = test_feat.z
    y_train = train_feat.y
    y_val = val_feat.y
    y_test = test_feat.y

    norm_stats: dict[str, Any] = {}
    if args.feature_standardize:
        z_mean = np.mean(z_train, axis=0, keepdims=True)
        z_std = np.std(z_train, axis=0, keepdims=True)
        z_train = standardize(z_train, z_mean, z_std)
        z_val = standardize(z_val, z_mean, z_std)
        z_test = standardize(z_test, z_mean, z_std)
        norm_stats["z_mean"] = z_mean.squeeze(0).tolist()
        norm_stats["z_std"] = z_std.squeeze(0).tolist()

    if args.target_standardize:
        y_mean = float(np.mean(y_train))
        y_std = float(np.std(y_train))
        y_train_n = (y_train - y_mean) / (y_std + 1e-8)
        y_val_n = (y_val - y_mean) / (y_std + 1e-8)
        y_test_n = (y_test - y_mean) / (y_std + 1e-8)
        target_info = {"y_mean": y_mean, "y_std": y_std}
    else:
        y_train_n, y_val_n, y_test_n = y_train, y_val, y_test
        target_info = {"y_mean": 0.0, "y_std": 1.0}

    train_ds = to_tensor_dataset(z_train, y_train_n)
    val_ds = to_tensor_dataset(z_val, y_val_n)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    probe = ProbeRegressor(
        in_dim=z_train.shape[1],
        probe_type=args.probe_type,
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state: dict[str, Any] | None = None
    patience_count = 0
    hist_epoch: list[int] = []
    hist_train: list[float] = []
    hist_val: list[float] = []

    print("Training yaw_rate probe...")
    for epoch in range(1, args.epochs + 1):
        probe.train()
        train_loss_acc = 0.0
        train_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = probe(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_acc += float(loss.item()) * int(xb.shape[0])
            train_n += int(xb.shape[0])
        train_loss = train_loss_acc / max(1, train_n)

        probe.eval()
        val_loss_acc = 0.0
        val_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = probe(xb)
                loss = criterion(pred, yb)
                val_loss_acc += float(loss.item()) * int(xb.shape[0])
                val_n += int(xb.shape[0])
        val_loss = val_loss_acc / max(1, val_n)

        hist_epoch.append(epoch)
        hist_train.append(train_loss)
        hist_val.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {
                "probe": probe.state_dict(),
                "epoch": epoch,
            }
            patience_count = 0
        else:
            patience_count += 1

        if epoch % 20 == 0 or epoch == 1:
            print(f"[probe] epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if patience_count >= args.patience:
            print(f"Early stopping at epoch={epoch} (patience={args.patience})")
            break

    if best_state is None:
        raise RuntimeError("Probe training failed: no best state saved.")
    probe.load_state_dict(best_state["probe"])
    best_epoch = int(best_state["epoch"])

    def predict(z_np: np.ndarray) -> np.ndarray:
        probe.eval()
        with torch.no_grad():
            xb = torch.from_numpy(z_np.astype(np.float32)).to(device)
            yp = probe(xb).detach().cpu().numpy()
        if args.target_standardize:
            yp = yp * target_info["y_std"] + target_info["y_mean"]
        return yp.astype(np.float32)

    train_pred = predict(z_train)
    val_pred = predict(z_val)
    test_pred = predict(z_test)

    train_metrics = regression_metrics(train_feat.y, train_pred)
    val_metrics = regression_metrics(val_feat.y, val_pred)
    test_metrics = regression_metrics(test_feat.y, test_pred)

    baseline_mean_val = float(np.mean(train_feat.y))
    mean_pred_train = np.full_like(train_feat.y, baseline_mean_val)
    mean_pred_val = np.full_like(val_feat.y, baseline_mean_val)
    mean_pred_test = np.full_like(test_feat.y, baseline_mean_val)
    baseline_mean_metrics = {
        "train": regression_metrics(train_feat.y, mean_pred_train),
        "val": regression_metrics(val_feat.y, mean_pred_val),
        "test": regression_metrics(test_feat.y, mean_pred_test),
    }

    yaw_t_baseline_metrics = {
        "train": regression_metrics(train_feat.y, train_feat.yaw_t_baseline),
        "val": regression_metrics(val_feat.y, val_feat.yaw_t_baseline),
        "test": regression_metrics(test_feat.y, test_feat.yaw_t_baseline),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # predictions
    for split_name, feat, pred in [
        ("train", train_feat, train_pred),
        ("val", val_feat, val_pred),
        ("test", test_feat, test_pred),
    ]:
        out_csv = args.out_dir / f"predictions_{split_name}.csv"
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "sample_file",
                    "stamp_t_ns",
                    "yaw_rate_true",
                    "yaw_rate_pred",
                    "yaw_rate_pred_minus_true",
                ],
            )
            writer.writeheader()
            for i in range(len(feat.sample_file)):
                writer.writerow(
                    {
                        "sample_file": feat.sample_file[i],
                        "stamp_t_ns": int(feat.stamp_t_ns[i]),
                        "yaw_rate_true": float(feat.y[i]),
                        "yaw_rate_pred": float(pred[i]),
                        "yaw_rate_pred_minus_true": float(pred[i] - feat.y[i]),
                    }
                )

    plots = make_plots(
        args.out_dir,
        history={
            "epoch": hist_epoch,
            "train_loss": hist_train,
            "val_loss": hist_val,
        },
        test_true=test_feat.y,
        test_pred=test_pred,
        test_stamp=test_feat.stamp_t_ns,
    )

    # Include Stage J1 graphs in the report for joint interpretation.
    j1_run_dir = args.checkpoint.parent
    stage_j1_graphs = {
        "loss_train_step_png": str((j1_run_dir / "loss_train_step.png").resolve()),
        "diagnostics_train_step_png": str((j1_run_dir / "diagnostics_train_step.png").resolve()),
        "val_epoch_metrics_png": str((j1_run_dir / "val_epoch_metrics.png").resolve()),
        "stage_j1_report_json": str((j1_run_dir / "stage_j1_report.json").resolve()),
    }

    summary = {
        "config": {
            "data_dir": str(args.data_dir.resolve()),
            "split_dir": str(args.split_dir.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "probe_type": args.probe_type,
            "hidden_dim": int(args.hidden_dim),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "feature_batch_size": int(args.feature_batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "patience": int(args.patience),
            "device": str(device),
            "feature_standardize": bool(args.feature_standardize),
            "target_standardize": bool(args.target_standardize),
            "encoder_use_modality_flags": bool(use_modality_flags),
            "seed": int(args.seed),
        },
        "train_status": {
            "best_epoch": best_epoch,
            "best_val_loss_normalized": best_val,
            "epochs_ran": len(hist_epoch),
        },
        "metrics_probe": {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        },
        "metrics_baseline_mean": baseline_mean_metrics,
        "metrics_baseline_yaw_t": yaw_t_baseline_metrics,
        "artifacts": {
            "predictions_train_csv": str((args.out_dir / "predictions_train.csv").resolve()),
            "predictions_val_csv": str((args.out_dir / "predictions_val.csv").resolve()),
            "predictions_test_csv": str((args.out_dir / "predictions_test.csv").resolve()),
            **plots,
        },
        "stage_j1_graphs": stage_j1_graphs,
    }

    with (args.out_dir / "probe_yaw_rate_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    torch.save(
        {
            "probe_state_dict": probe.state_dict(),
            "probe_type": args.probe_type,
            "hidden_dim": args.hidden_dim,
            "target_info": target_info,
            "feature_standardize": args.feature_standardize,
            "target_standardize": args.target_standardize,
            "norm_stats": norm_stats,
            "latent_dim": latent_dim,
            "ego_dim": ego_dim,
            "checkpoint_encoder": str(args.checkpoint.resolve()),
        },
        args.out_dir / "probe_yaw_rate.pt",
    )

    print("Yaw-rate probe finished.")
    print(f"  out_dir={args.out_dir}")
    print(f"  best_epoch={best_epoch}")
    print(f"  test_rmse={test_metrics['rmse']:.6f}")
    print(f"  test_r2={test_metrics['r2']:.6f}")
    print(f"  test_pearson={test_metrics['pearson']:.6f}")


if __name__ == "__main__":
    main()
