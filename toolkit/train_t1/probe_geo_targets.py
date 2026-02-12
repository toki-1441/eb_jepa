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


EARTH_RADIUS_M = 6378137.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen-encoder probe for yaw_rate / curvature / lateral_offset at t+delta."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--target",
        type=str,
        choices=["yaw_rate", "curvature", "lateral_offset"],
        required=True,
    )
    parser.add_argument(
        "--centerline-split",
        type=str,
        default="train",
        choices=["train", "val", "test"],
        help="Which split to use for centerline fitting (for curvature/lateral_offset).",
    )
    parser.add_argument("--centerline-smooth-window", type=int, default=11)
    parser.add_argument("--centerline-min-spacing-m", type=float, default=0.05)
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


@dataclass
class ProbeItem:
    sample_file: str
    stamp_t_ns: int
    img_hist: torch.Tensor
    scan_hist: torch.Tensor
    scan_mask_hist: torch.Tensor
    ego_hist: torch.Tensor
    target: float
    baseline: float


class GeoProbeDataset(Dataset):
    def __init__(self, items: list[ProbeItem]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        it = self.items[idx]
        return {
            "sample_file": it.sample_file,
            "stamp_t_ns": it.stamp_t_ns,
            "img_hist": it.img_hist,
            "scan_hist": it.scan_hist,
            "scan_mask_hist": it.scan_mask_hist,
            "ego_hist": it.ego_hist,
            "target": torch.tensor(it.target, dtype=torch.float32),
            "baseline": torch.tensor(it.baseline, dtype=torch.float32),
        }


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "sample_file": [b["sample_file"] for b in batch],
        "stamp_t_ns": torch.tensor([b["stamp_t_ns"] for b in batch], dtype=torch.int64),
    }
    for k in ["img_hist", "scan_hist", "scan_mask_hist", "ego_hist", "target", "baseline"]:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"sample_file": batch["sample_file"], "stamp_t_ns": batch["stamp_t_ns"]}
    for k in ["img_hist", "scan_hist", "scan_mask_hist", "ego_hist", "target", "baseline"]:
        out[k] = batch[k].to(device, non_blocking=True)
    return out


def latlon_to_xy(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    lat0_rad = np.deg2rad(lat0)
    lon0_rad = np.deg2rad(lon0)
    x = (lon_rad - lon0_rad) * math.cos(lat0_rad) * EARTH_RADIUS_M
    y = (lat_rad - lat0_rad) * EARTH_RADIUS_M
    return x, y


def moving_average_1d(v: np.ndarray, w: int) -> np.ndarray:
    if v.size == 0:
        return v
    ww = max(1, min(w, v.size))
    if ww == 1:
        return v.copy()
    k = np.ones((ww,), dtype=np.float64) / float(ww)
    return np.convolve(v, k, mode="same")


def dedup_by_spacing(xy: np.ndarray, min_spacing_m: float) -> np.ndarray:
    if xy.shape[0] <= 1:
        return xy
    out = [xy[0]]
    for i in range(1, xy.shape[0]):
        if np.linalg.norm(xy[i] - out[-1]) >= min_spacing_m:
            out.append(xy[i])
    if len(out) < 3:
        return xy
    return np.asarray(out, dtype=np.float64)


def curvature_three_points(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    a = np.linalg.norm(p1 - p0)
    b = np.linalg.norm(p2 - p1)
    c = np.linalg.norm(p2 - p0)
    if a < 1e-9 or b < 1e-9 or c < 1e-9:
        return 0.0
    area2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
    return float(2.0 * area2 / (a * b * c))


@dataclass
class Centerline:
    xy: np.ndarray
    curvature: np.ndarray
    lat0: float
    lon0: float


def build_centerline(data_dir: Path, split_rows: list[dict[str, str]], smooth_w: int, min_spacing_m: float) -> Centerline:
    stamps: list[int] = []
    lat_list: list[float] = []
    lon_list: list[float] = []
    for row in split_rows:
        sample_path = data_dir / row["sample_file"]
        with np.load(sample_path) as npz:
            if int(npz["gnss_valid_t1"]) != 1:
                continue
            g = npz["gnss_t1"].astype(np.float64)
            stamps.append(int(npz["stamp_t1"]))
            lat_list.append(float(g[0]))
            lon_list.append(float(g[1]))
    if len(stamps) < 10:
        raise RuntimeError("Not enough GNSS points for centerline construction.")

    order = np.argsort(np.asarray(stamps, dtype=np.int64))
    lat = np.asarray(lat_list, dtype=np.float64)[order]
    lon = np.asarray(lon_list, dtype=np.float64)[order]
    lat0 = float(np.mean(lat))
    lon0 = float(np.mean(lon))
    x, y = latlon_to_xy(lat, lon, lat0=lat0, lon0=lon0)
    x = moving_average_1d(x, smooth_w)
    y = moving_average_1d(y, smooth_w)
    xy = np.stack([x, y], axis=1).astype(np.float64)
    xy = dedup_by_spacing(xy, min_spacing_m=min_spacing_m)
    if xy.shape[0] < 5:
        raise RuntimeError("Centerline too short after dedup.")

    k = np.zeros((xy.shape[0],), dtype=np.float64)
    for i in range(1, xy.shape[0] - 1):
        k[i] = curvature_three_points(xy[i - 1], xy[i], xy[i + 1])
    k[0] = k[1]
    k[-1] = k[-2]
    return Centerline(xy=xy, curvature=k, lat0=lat0, lon0=lon0)


def nearest_segment_and_projection(q: np.ndarray, xy: np.ndarray) -> tuple[int, float, np.ndarray, float]:
    # returns: seg index i (between i and i+1), t in [0,1], projection point, signed distance
    best_i = 0
    best_t = 0.0
    best_p = xy[0]
    best_d2 = float("inf")
    best_signed = 0.0
    for i in range(xy.shape[0] - 1):
        p0 = xy[i]
        p1 = xy[i + 1]
        v = p1 - p0
        vv = float(np.dot(v, v))
        if vv < 1e-12:
            continue
        t = float(np.dot(q - p0, v) / vv)
        t = max(0.0, min(1.0, t))
        p = p0 + t * v
        diff = q - p
        d2 = float(np.dot(diff, diff))
        if d2 < best_d2:
            best_d2 = d2
            best_i = i
            best_t = t
            best_p = p
            cross_z = float(v[0] * (q[1] - p0[1]) - v[1] * (q[0] - p0[0]))
            best_signed = math.copysign(math.sqrt(max(d2, 0.0)), cross_z if abs(cross_z) > 1e-12 else 1.0)
    return best_i, best_t, best_p, best_signed


def target_from_sample(
    npz: Any,
    target_name: str,
    centerline: Centerline | None,
) -> tuple[float | None, float | None]:
    if target_name == "yaw_rate":
        y = float(npz["ego_t1"][0])
        baseline = float(npz["ego_hist"][-1, 0])
        return y, baseline

    if centerline is None:
        raise RuntimeError("centerline is required for curvature/lateral_offset.")
    if int(npz["gnss_valid_t1"]) != 1:
        return None, None

    gnss = npz["gnss_t1"].astype(np.float64)
    lat = np.asarray([float(gnss[0])], dtype=np.float64)
    lon = np.asarray([float(gnss[1])], dtype=np.float64)
    x, y = latlon_to_xy(lat, lon, lat0=centerline.lat0, lon0=centerline.lon0)
    q = np.asarray([x[0], y[0]], dtype=np.float64)
    seg_i, t, _, signed_dist = nearest_segment_and_projection(q, centerline.xy)
    curv = float((1.0 - t) * centerline.curvature[seg_i] + t * centerline.curvature[seg_i + 1])

    if target_name == "curvature":
        return curv, 0.0
    if target_name == "lateral_offset":
        return float(signed_dist), 0.0
    raise ValueError(f"Unknown target_name: {target_name}")


@dataclass
class SplitData:
    sample_file: list[str]
    stamp_t_ns: np.ndarray
    z: np.ndarray
    y: np.ndarray
    baseline: np.ndarray


def build_items_for_split(
    data_dir: Path,
    rows: list[dict[str, str]],
    target_name: str,
    centerline: Centerline | None,
) -> list[ProbeItem]:
    items: list[ProbeItem] = []
    for row in rows:
        sample_file = row["sample_file"]
        sample_path = data_dir / sample_file
        with np.load(sample_path) as npz:
            y, baseline = target_from_sample(npz, target_name=target_name, centerline=centerline)
            if y is None or baseline is None or not np.isfinite(y):
                continue
            items.append(
                ProbeItem(
                    sample_file=sample_file,
                    stamp_t_ns=int(row["stamp_t_ns"]),
                    img_hist=torch.from_numpy(npz["img_hist"].astype(np.float32)),
                    scan_hist=torch.from_numpy(npz["scan_hist"].astype(np.float32)),
                    scan_mask_hist=torch.from_numpy(npz["scan_mask_hist"].astype(np.float32)),
                    ego_hist=torch.from_numpy(npz["ego_hist"].astype(np.float32)),
                    target=float(y),
                    baseline=float(baseline),
                )
            )
    if not items:
        raise RuntimeError("No valid items built for split.")
    return items


def extract_features(
    encoder: MultiModalEncoder,
    dataset: GeoProbeDataset,
    device: torch.device,
    feature_batch_size: int,
    use_modality_flags: bool,
) -> SplitData:
    loader = DataLoader(
        dataset,
        batch_size=feature_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=False,
    )
    sample_files: list[str] = []
    stamps: list[int] = []
    zs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    baselines: list[np.ndarray] = []

    encoder.eval()
    with torch.no_grad():
        for batch in loader:
            b = to_device(batch, device)
            flags = None
            if use_modality_flags:
                flags = torch.zeros(
                    (int(b["img_hist"].shape[0]), 3),
                    device=device,
                    dtype=b["img_hist"].dtype,
                )
            z = encoder(
                b["img_hist"],
                b["scan_hist"],
                b["scan_mask_hist"],
                b["ego_hist"],
                modality_flags=flags,
            )
            sample_files.extend(batch["sample_file"])
            stamps.extend(batch["stamp_t_ns"].tolist())
            zs.append(z.detach().cpu().numpy())
            ys.append(b["target"].detach().cpu().numpy())
            baselines.append(b["baseline"].detach().cpu().numpy())

    return SplitData(
        sample_file=sample_files,
        stamp_t_ns=np.asarray(stamps, dtype=np.int64),
        z=np.concatenate(zs, axis=0).astype(np.float32),
        y=np.concatenate(ys, axis=0).astype(np.float32),
        baseline=np.concatenate(baselines, axis=0).astype(np.float32),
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
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "pearson": corr}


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
    target_name: str,
    history: dict[str, list[float]],
    test_true: np.ndarray,
    test_pred: np.ndarray,
    test_stamp: np.ndarray,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    loss_curve = out_dir / f"probe_{target_name}_loss_curve.png"
    scatter = out_dir / f"probe_{target_name}_scatter_test.png"
    residual_hist = out_dir / f"probe_{target_name}_residual_hist_test.png"
    timeseries = out_dir / f"probe_{target_name}_timeseries_test.png"

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(history["epoch"], history["train_loss"], label="train_loss", linewidth=2.0)
    ax.plot(history["epoch"], history["val_loss"], label="val_loss", linewidth=2.0)
    ax.set_title(f"{target_name} Probe Loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(loss_curve, dpi=170)
    plt.close(fig)

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter(test_true, test_pred, s=14, alpha=0.65)
    lo = float(min(np.min(test_true), np.min(test_pred)))
    hi = float(max(np.max(test_true), np.max(test_pred)))
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2)
    ax.set_title(f"{target_name} Probe: Test True vs Pred")
    ax.set_xlabel("true")
    ax.set_ylabel("pred")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(scatter, dpi=170)
    plt.close(fig)

    resid = test_pred - test_true
    fig = plt.figure(figsize=(8, 4))
    ax = fig.add_subplot(1, 1, 1)
    ax.hist(resid, bins=40, alpha=0.8)
    ax.set_title(f"{target_name} Probe: Test Residual Histogram")
    ax.set_xlabel("pred - true")
    ax.set_ylabel("count")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(residual_hist, dpi=170)
    plt.close(fig)

    order = np.argsort(test_stamp)
    t_true = test_true[order]
    t_pred = test_pred[order]
    n_show = min(120, t_true.shape[0])
    fig = plt.figure(figsize=(12, 4))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(np.arange(n_show), t_true[:n_show], label="true", linewidth=2.0)
    ax.plot(np.arange(n_show), t_pred[:n_show], label="pred", linewidth=2.0)
    ax.set_title(f"{target_name} Probe: Test Sequence (first 120 by time)")
    ax.set_xlabel("sample index")
    ax.set_ylabel(target_name)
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

    centerline = None
    centerline_info: dict[str, Any] = {}
    if args.target in {"curvature", "lateral_offset"}:
        ref_rows = load_rows(args.split_dir / f"{args.centerline_split}.csv")
        centerline = build_centerline(
            args.data_dir,
            ref_rows,
            smooth_w=args.centerline_smooth_window,
            min_spacing_m=args.centerline_min_spacing_m,
        )
        centerline_info = {
            "n_points": int(centerline.xy.shape[0]),
            "lat0": float(centerline.lat0),
            "lon0": float(centerline.lon0),
            "smooth_window": int(args.centerline_smooth_window),
            "min_spacing_m": float(args.centerline_min_spacing_m),
            "centerline_split": args.centerline_split,
        }

    train_items = build_items_for_split(args.data_dir, train_rows, args.target, centerline=centerline)
    val_items = build_items_for_split(args.data_dir, val_rows, args.target, centerline=centerline)
    test_items = build_items_for_split(args.data_dir, test_rows, args.target, centerline=centerline)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    latent_dim = int(ckpt.get("args", {}).get("latent_dim", 256))
    use_modality_flags = bool(ckpt.get("args", {}).get("use_modality_flags", False))
    ego_dim = int(train_items[0].ego_hist.shape[-1])

    encoder = MultiModalEncoder(
        ego_dim=ego_dim,
        latent_dim=latent_dim,
        use_modality_flags=use_modality_flags,
    ).to(device)
    encoder.load_state_dict(ckpt["online_encoder"])
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()

    train_feat = extract_features(
        encoder,
        GeoProbeDataset(train_items),
        device=device,
        feature_batch_size=args.feature_batch_size,
        use_modality_flags=use_modality_flags,
    )
    val_feat = extract_features(
        encoder,
        GeoProbeDataset(val_items),
        device=device,
        feature_batch_size=args.feature_batch_size,
        use_modality_flags=use_modality_flags,
    )
    test_feat = extract_features(
        encoder,
        GeoProbeDataset(test_items),
        device=device,
        feature_batch_size=args.feature_batch_size,
        use_modality_flags=use_modality_flags,
    )

    z_train, z_val, z_test = train_feat.z, val_feat.z, test_feat.z
    y_train, y_val, y_test = train_feat.y, val_feat.y, test_feat.y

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
        target_info = {"y_mean": y_mean, "y_std": y_std}
    else:
        y_train_n, y_val_n = y_train, y_val
        target_info = {"y_mean": 0.0, "y_std": 1.0}

    train_loader = DataLoader(to_tensor_dataset(z_train, y_train_n), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(to_tensor_dataset(z_val, y_val_n), batch_size=args.batch_size, shuffle=False, num_workers=0)

    probe = ProbeRegressor(z_train.shape[1], args.probe_type, args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state: dict[str, Any] | None = None
    patience_count = 0
    hist_epoch: list[int] = []
    hist_train: list[float] = []
    hist_val: list[float] = []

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
            best_state = {"probe": probe.state_dict(), "epoch": epoch}
            patience_count = 0
        else:
            patience_count += 1

        if patience_count >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("Probe training failed.")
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

    metrics_probe = {
        "train": regression_metrics(train_feat.y, train_pred),
        "val": regression_metrics(val_feat.y, val_pred),
        "test": regression_metrics(test_feat.y, test_pred),
    }
    mean_baseline = float(np.mean(train_feat.y))
    metrics_baseline_mean = {
        "train": regression_metrics(train_feat.y, np.full_like(train_feat.y, mean_baseline)),
        "val": regression_metrics(val_feat.y, np.full_like(val_feat.y, mean_baseline)),
        "test": regression_metrics(test_feat.y, np.full_like(test_feat.y, mean_baseline)),
    }
    metrics_baseline_ref = {
        "train": regression_metrics(train_feat.y, train_feat.baseline),
        "val": regression_metrics(val_feat.y, val_feat.baseline),
        "test": regression_metrics(test_feat.y, test_feat.baseline),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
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
                    f"{args.target}_true",
                    f"{args.target}_pred",
                    f"{args.target}_pred_minus_true",
                    f"{args.target}_baseline_ref",
                ],
            )
            writer.writeheader()
            for i in range(len(feat.sample_file)):
                writer.writerow(
                    {
                        "sample_file": feat.sample_file[i],
                        "stamp_t_ns": int(feat.stamp_t_ns[i]),
                        f"{args.target}_true": float(feat.y[i]),
                        f"{args.target}_pred": float(pred[i]),
                        f"{args.target}_pred_minus_true": float(pred[i] - feat.y[i]),
                        f"{args.target}_baseline_ref": float(feat.baseline[i]),
                    }
                )

    plots = make_plots(
        args.out_dir,
        target_name=args.target,
        history={"epoch": hist_epoch, "train_loss": hist_train, "val_loss": hist_val},
        test_true=test_feat.y,
        test_pred=test_pred,
        test_stamp=test_feat.stamp_t_ns,
    )

    summary = {
        "target": args.target,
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
            "centerline": centerline_info,
        },
        "train_status": {
            "best_epoch": int(best_epoch),
            "best_val_loss_normalized": float(best_val),
            "epochs_ran": len(hist_epoch),
            "n_train": int(train_feat.y.shape[0]),
            "n_val": int(val_feat.y.shape[0]),
            "n_test": int(test_feat.y.shape[0]),
        },
        "metrics_probe": metrics_probe,
        "metrics_baseline_mean": metrics_baseline_mean,
        "metrics_baseline_ref": metrics_baseline_ref,
        "artifacts": {
            "predictions_train_csv": str((args.out_dir / "predictions_train.csv").resolve()),
            "predictions_val_csv": str((args.out_dir / "predictions_val.csv").resolve()),
            "predictions_test_csv": str((args.out_dir / "predictions_test.csv").resolve()),
            **plots,
        },
    }

    with (args.out_dir / "probe_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    torch.save(
        {
            "probe_state_dict": probe.state_dict(),
            "target": args.target,
            "probe_type": args.probe_type,
            "hidden_dim": args.hidden_dim,
            "target_info": target_info,
            "feature_standardize": args.feature_standardize,
            "target_standardize": args.target_standardize,
            "norm_stats": norm_stats,
            "latent_dim": latent_dim,
            "ego_dim": ego_dim,
            "checkpoint_encoder": str(args.checkpoint.resolve()),
            "centerline": centerline_info,
        },
        args.out_dir / "probe_model.pt",
    )

    print("Geo probe finished.")
    print(f"  target={args.target}")
    print(f"  out_dir={args.out_dir}")
    print(f"  best_epoch={best_epoch}")
    print(f"  test_rmse={metrics_probe['test']['rmse']:.6f}")
    print(f"  test_r2={metrics_probe['test']['r2']:.6f}")
    print(f"  test_pearson={metrics_probe['test']['pearson']:.6f}")


if __name__ == "__main__":
    main()
