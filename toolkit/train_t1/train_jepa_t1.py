from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train JEPA (t -> t+1) on extracted NPZ dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits/t1"))
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--val-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/jepa_t1"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--ema-m", type=float, default=0.99)
    parser.add_argument("--lambda-var", type=float, default=1.0)
    parser.add_argument("--lambda-cov", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--var-eps", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every-epochs", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        choices=["none", "cosine"],
        default="none",
    )
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument(
        "--drop-p-cam",
        type=float,
        default=0.0,
        help="Modality dropout probability for camera history (Stage J2).",
    )
    parser.add_argument(
        "--drop-p-scan",
        type=float,
        default=0.0,
        help="Modality dropout probability for scan history (Stage J2).",
    )
    parser.add_argument(
        "--drop-p-ego",
        type=float,
        default=0.0,
        help="Modality dropout probability for ego history (Stage J2).",
    )
    parser.add_argument(
        "--use-modality-flags",
        action="store_true",
        help="Append [cam_missing, scan_missing, ego_missing] flags to fusion input.",
    )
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


def load_split_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader]
    if not rows:
        raise RuntimeError(f"No rows in split CSV: {csv_path}")
    return rows


class JepaNpzDataset(Dataset):
    def __init__(self, data_dir: Path, rows: list[dict[str, str]]) -> None:
        self.data_dir = data_dir
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        sample_path = self.data_dir / row["sample_file"]
        with np.load(sample_path) as npz:
            img_hist = npz["img_hist"].astype(np.float32)
            scan_hist = npz["scan_hist"].astype(np.float32)
            scan_mask_hist = npz["scan_mask_hist"].astype(np.float32)
            ego_hist = npz["ego_hist"].astype(np.float32)
            img_t1 = npz["img_t1"].astype(np.float32)
            scan_t1 = npz["scan_t1"].astype(np.float32)
            scan_mask_t1 = npz["scan_mask_t1"].astype(np.float32)
            ego_t1 = npz["ego_t1"].astype(np.float32)

        return {
            "img_hist": torch.from_numpy(img_hist),
            "scan_hist": torch.from_numpy(scan_hist),
            "scan_mask_hist": torch.from_numpy(scan_mask_hist),
            "ego_hist": torch.from_numpy(ego_hist),
            "img_t1": torch.from_numpy(img_t1),
            "scan_t1": torch.from_numpy(scan_t1),
            "scan_mask_t1": torch.from_numpy(scan_mask_t1),
            "ego_t1": torch.from_numpy(ego_t1),
        }


class ImgEncoder(nn.Module):
    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*T, 3, H, W]
        if x.shape[-1] > 160:
            x = F.interpolate(x, size=(90, 160), mode="bilinear", align_corners=False)
        h = self.conv(x).flatten(1)
        return self.fc(h)


class ScanEncoder(nn.Module):
    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*T, 2, N]
        h = self.net(x).flatten(1)
        return self.fc(h)


class EgoEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiModalEncoder(nn.Module):
    def __init__(self, ego_dim: int, latent_dim: int, use_modality_flags: bool = False) -> None:
        super().__init__()
        self.use_modality_flags = bool(use_modality_flags)
        self.img_encoder = ImgEncoder(out_dim=256)
        self.scan_encoder = ScanEncoder(out_dim=256)
        self.ego_encoder = EgoEncoder(in_dim=ego_dim, out_dim=96)
        fusion_in_dim = 256 + 256 + 96 + (3 if self.use_modality_flags else 0)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, 512),
            nn.SiLU(inplace=True),
            nn.Linear(512, latent_dim),
        )

    def forward(
        self,
        img_seq: torch.Tensor,
        scan_seq: torch.Tensor,
        scan_mask_seq: torch.Tensor,
        ego_seq: torch.Tensor,
        modality_flags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # img_seq: [B, T, 3, H, W]
        # scan_seq: [B, T, N]
        # scan_mask_seq: [B, T, N]
        # ego_seq: [B, T, D]
        bsz, tlen = img_seq.shape[0], img_seq.shape[1]

        img_bt = img_seq.reshape(bsz * tlen, *img_seq.shape[2:])
        img_feat = self.img_encoder(img_bt).reshape(bsz, tlen, -1).mean(dim=1)

        scan_2ch = torch.stack([scan_seq, scan_mask_seq], dim=2)  # [B, T, 2, N]
        scan_bt = scan_2ch.reshape(bsz * tlen, 2, scan_seq.shape[-1])
        scan_feat = self.scan_encoder(scan_bt).reshape(bsz, tlen, -1).mean(dim=1)

        ego_bt = ego_seq.reshape(bsz * tlen, ego_seq.shape[-1])
        ego_feat = self.ego_encoder(ego_bt).reshape(bsz, tlen, -1).mean(dim=1)

        parts = [img_feat, scan_feat, ego_feat]
        if self.use_modality_flags:
            if modality_flags is None:
                modality_flags = torch.zeros((bsz, 3), device=img_seq.device, dtype=img_seq.dtype)
            if modality_flags.shape != (bsz, 3):
                raise ValueError(
                    f"modality_flags must have shape ({bsz}, 3), got {tuple(modality_flags.shape)}"
                )
            parts.append(modality_flags)
        fused = torch.cat(parts, dim=1)
        z = self.fusion(fused)
        return z


class Predictor(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(inplace=True),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def update_ema(target: nn.Module, online: nn.Module, m: float) -> None:
    with torch.no_grad():
        for p_t, p_o in zip(target.parameters(), online.parameters()):
            p_t.mul_(m).add_(p_o, alpha=1.0 - m)


def variance_loss(z: torch.Tensor, gamma: float, eps: float) -> torch.Tensor:
    if z.shape[0] <= 1:
        return z.new_tensor(0.0)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return torch.mean(F.relu(gamma - std))


def covariance_loss(z: torch.Tensor) -> torch.Tensor:
    n, d = z.shape
    if n <= 1:
        return z.new_tensor(0.0)
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / (n - 1)
    cov_off = cov - torch.diag(torch.diag(cov))
    return (cov_off.pow(2).sum()) / d


def batch_cosine_stats(z: torch.Tensor) -> dict[str, float]:
    if z.shape[0] < 2:
        return {"cos_mean": float("nan"), "cos_p95": float("nan"), "cos_max": float("nan")}
    z_norm = F.normalize(z, dim=1, eps=1e-8)
    sim = z_norm @ z_norm.T
    mask = torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)
    vals = sim[mask]
    return {
        "cos_mean": float(vals.mean().item()),
        "cos_p95": float(torch.quantile(vals, 0.95).item()),
        "cos_max": float(vals.max().item()),
    }


def offdiag_abs_mean(z: torch.Tensor) -> float:
    if z.shape[0] <= 1:
        return float("nan")
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return float(off.abs().mean().item())


@dataclass
class LossBundle:
    total: torch.Tensor
    pred: torch.Tensor
    var: torch.Tensor
    cov: torch.Tensor


def build_loss(
    z_t: torch.Tensor,
    z_hat_t1: torch.Tensor,
    z_t1_target: torch.Tensor,
    *,
    lambda_var: float,
    lambda_cov: float,
    gamma: float,
    var_eps: float,
) -> LossBundle:
    loss_pred = F.mse_loss(z_hat_t1, z_t1_target.detach())
    loss_var = 0.5 * (
        variance_loss(z_t, gamma=gamma, eps=var_eps)
        + variance_loss(z_hat_t1, gamma=gamma, eps=var_eps)
    )
    loss_cov = 0.5 * (covariance_loss(z_t) + covariance_loss(z_hat_t1))
    total = loss_pred + lambda_var * loss_var + lambda_cov * loss_cov
    return LossBundle(total=total, pred=loss_pred, var=loss_var, cov=loss_cov)


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def sample_modality_flags(
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    drop_p_cam: float,
    drop_p_scan: float,
    drop_p_ego: float,
) -> torch.Tensor:
    flags = torch.zeros((batch_size, 3), device=device, dtype=dtype)
    if drop_p_cam > 0.0:
        flags[:, 0] = (torch.rand(batch_size, device=device) < drop_p_cam).to(dtype)
    if drop_p_scan > 0.0:
        flags[:, 1] = (torch.rand(batch_size, device=device) < drop_p_scan).to(dtype)
    if drop_p_ego > 0.0:
        flags[:, 2] = (torch.rand(batch_size, device=device) < drop_p_ego).to(dtype)
    return flags


def apply_modality_dropout(
    img_hist: torch.Tensor,
    scan_hist: torch.Tensor,
    scan_mask_hist: torch.Tensor,
    ego_hist: torch.Tensor,
    modality_flags: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if modality_flags is None:
        return img_hist, scan_hist, scan_mask_hist, ego_hist

    cam_keep = (1.0 - modality_flags[:, 0]).view(-1, 1, 1, 1, 1)
    scan_keep = (1.0 - modality_flags[:, 1]).view(-1, 1, 1)
    ego_keep = (1.0 - modality_flags[:, 2]).view(-1, 1, 1)
    return (
        img_hist * cam_keep,
        scan_hist * scan_keep,
        scan_mask_hist * scan_keep,
        ego_hist * ego_keep,
    )


def evaluate(
    online_encoder: MultiModalEncoder,
    target_encoder: MultiModalEncoder,
    predictor: Predictor,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, float]:
    online_encoder.eval()
    target_encoder.eval()
    predictor.eval()

    totals = {
        "loss_total": 0.0,
        "loss_pred": 0.0,
        "loss_var": 0.0,
        "loss_cov": 0.0,
        "std_mean": 0.0,
        "std_min": 0.0,
        "offdiag_cov_abs_mean": 0.0,
        "cos_mean": 0.0,
        "cos_p95": 0.0,
        "cos_max": 0.0,
    }
    n_batches = 0

    with torch.no_grad():
        for bidx, batch in enumerate(loader):
            if args.max_val_batches is not None and bidx >= args.max_val_batches:
                break
            batch = to_device(batch, device)
            bsz = int(batch["img_hist"].shape[0])
            modality_flags = None
            if args.use_modality_flags:
                modality_flags = torch.zeros((bsz, 3), device=device, dtype=batch["img_hist"].dtype)
            z_t = online_encoder(
                batch["img_hist"],
                batch["scan_hist"],
                batch["scan_mask_hist"],
                batch["ego_hist"],
                modality_flags=modality_flags,
            )
            z_t1_target = target_encoder(
                batch["img_t1"].unsqueeze(1),
                batch["scan_t1"].unsqueeze(1),
                batch["scan_mask_t1"].unsqueeze(1),
                batch["ego_t1"].unsqueeze(1),
                modality_flags=modality_flags,
            )
            z_hat = predictor(z_t)
            bundle = build_loss(
                z_t,
                z_hat,
                z_t1_target,
                lambda_var=args.lambda_var,
                lambda_cov=args.lambda_cov,
                gamma=args.gamma,
                var_eps=args.var_eps,
            )

            z_std = torch.std(z_t, dim=0, unbiased=False)
            cos_stats = batch_cosine_stats(z_t)

            totals["loss_total"] += float(bundle.total.item())
            totals["loss_pred"] += float(bundle.pred.item())
            totals["loss_var"] += float(bundle.var.item())
            totals["loss_cov"] += float(bundle.cov.item())
            totals["std_mean"] += float(z_std.mean().item())
            totals["std_min"] += float(z_std.min().item())
            totals["offdiag_cov_abs_mean"] += offdiag_abs_mean(z_t)
            totals["cos_mean"] += cos_stats["cos_mean"]
            totals["cos_p95"] += cos_stats["cos_p95"]
            totals["cos_max"] += cos_stats["cos_max"]
            n_batches += 1

    if n_batches == 0:
        return {k: float("nan") for k in totals}
    return {k: v / n_batches for k, v in totals.items()}


def save_checkpoint(
    path: Path,
    epoch: int,
    online_encoder: MultiModalEncoder,
    target_encoder: MultiModalEncoder,
    predictor: Predictor,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
) -> None:
    ckpt = {
        "epoch": epoch,
        "online_encoder": online_encoder.state_dict(),
        "target_encoder": target_encoder.state_dict(),
        "predictor": predictor.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
    }
    torch.save(ckpt, path)


def append_csv_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def args_to_jsonable(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in vars(args).items():
        if isinstance(v, Path):
            out[k] = str(v)
        else:
            out[k] = v
    return out


def main() -> None:
    args = parse_args()
    for name in ["drop_p_cam", "drop_p_scan", "drop_p_ego"]:
        p = float(getattr(args, name))
        if p < 0.0 or p > 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {p}")
    if not args.use_modality_flags and (
        args.drop_p_cam > 0.0 or args.drop_p_scan > 0.0 or args.drop_p_ego > 0.0
    ):
        args.use_modality_flags = True

    set_seed(args.seed)
    device = choose_device(args.device)

    train_csv = args.train_csv or (args.split_dir / "train.csv")
    val_csv = args.val_csv or (args.split_dir / "val.csv")
    train_rows = load_split_rows(train_csv)
    val_rows = load_split_rows(val_csv)

    train_set = JepaNpzDataset(args.data_dir, train_rows)
    val_set = JepaNpzDataset(args.data_dir, val_rows)
    train_loader = make_loader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = make_loader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = out_dir / "metrics_train.csv"
    val_csv_log = out_dir / "metrics_val.csv"
    config_json = out_dir / "train_config.json"
    with config_json.open("w", encoding="utf-8") as f:
        json.dump(args_to_jsonable(args), f, indent=2)

    probe_sample = train_set[0]
    ego_dim = int(probe_sample["ego_hist"].shape[-1])

    online_encoder = MultiModalEncoder(
        ego_dim=ego_dim,
        latent_dim=args.latent_dim,
        use_modality_flags=args.use_modality_flags,
    ).to(device)
    target_encoder = MultiModalEncoder(
        ego_dim=ego_dim,
        latent_dim=args.latent_dim,
        use_modality_flags=args.use_modality_flags,
    ).to(device)
    predictor = Predictor(latent_dim=args.latent_dim).to(device)
    target_encoder.load_state_dict(online_encoder.state_dict())
    for p in target_encoder.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        list(online_encoder.parameters()) + list(predictor.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = None
    if args.lr_scheduler == "cosine":
        steps_per_epoch = len(train_loader)
        if args.max_train_batches is not None:
            steps_per_epoch = min(steps_per_epoch, args.max_train_batches)
        total_sched_steps = max(1, steps_per_epoch * args.epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_sched_steps,
            eta_min=args.min_lr,
        )

    best_val = math.inf
    global_step = 0
    start_time = time.time()

    print("Training started.")
    print(f"  device={device}")
    print(f"  train_samples={len(train_set)} val_samples={len(val_set)}")
    print(f"  batch_size={args.batch_size} epochs={args.epochs} latent_dim={args.latent_dim}")
    print(
        f"  modality_dropout(cam,scan,ego)=({args.drop_p_cam:.2f},{args.drop_p_scan:.2f},{args.drop_p_ego:.2f}) "
        f"use_modality_flags={args.use_modality_flags}"
    )

    for epoch in range(1, args.epochs + 1):
        online_encoder.train()
        predictor.train()
        target_encoder.eval()

        for bidx, batch in enumerate(train_loader):
            if args.max_train_batches is not None and bidx >= args.max_train_batches:
                break
            batch = to_device(batch, device)
            bsz = int(batch["img_hist"].shape[0])
            modality_flags = None
            if args.use_modality_flags:
                modality_flags = sample_modality_flags(
                    batch_size=bsz,
                    device=device,
                    dtype=batch["img_hist"].dtype,
                    drop_p_cam=float(args.drop_p_cam),
                    drop_p_scan=float(args.drop_p_scan),
                    drop_p_ego=float(args.drop_p_ego),
                )

            img_hist_in, scan_hist_in, scan_mask_hist_in, ego_hist_in = apply_modality_dropout(
                batch["img_hist"],
                batch["scan_hist"],
                batch["scan_mask_hist"],
                batch["ego_hist"],
                modality_flags=modality_flags,
            )

            z_t = online_encoder(
                img_hist_in,
                scan_hist_in,
                scan_mask_hist_in,
                ego_hist_in,
                modality_flags=modality_flags,
            )
            with torch.no_grad():
                z_t1_target = target_encoder(
                    batch["img_t1"].unsqueeze(1),
                    batch["scan_t1"].unsqueeze(1),
                    batch["scan_mask_t1"].unsqueeze(1),
                    batch["ego_t1"].unsqueeze(1),
                    modality_flags=(
                        torch.zeros((bsz, 3), device=device, dtype=batch["img_hist"].dtype)
                        if args.use_modality_flags
                        else None
                    ),
                )
            z_hat = predictor(z_t)

            bundle = build_loss(
                z_t,
                z_hat,
                z_t1_target,
                lambda_var=args.lambda_var,
                lambda_cov=args.lambda_cov,
                gamma=args.gamma,
                var_eps=args.var_eps,
            )

            optimizer.zero_grad(set_to_none=True)
            bundle.total.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            update_ema(target_encoder, online_encoder, m=args.ema_m)

            z_std = torch.std(z_t, dim=0, unbiased=False)
            cos_stats = batch_cosine_stats(z_t)
            row = {
                "epoch": epoch,
                "step": global_step,
                "loss_total": float(bundle.total.item()),
                "loss_pred": float(bundle.pred.item()),
                "loss_var": float(bundle.var.item()),
                "loss_cov": float(bundle.cov.item()),
                "std_mean": float(z_std.mean().item()),
                "std_min": float(z_std.min().item()),
                "offdiag_cov_abs_mean": offdiag_abs_mean(z_t),
                "cos_mean": cos_stats["cos_mean"],
                "cos_p95": cos_stats["cos_p95"],
                "cos_max": cos_stats["cos_max"],
                "drop_cam_ratio": (
                    float(modality_flags[:, 0].mean().item()) if modality_flags is not None else 0.0
                ),
                "drop_scan_ratio": (
                    float(modality_flags[:, 1].mean().item()) if modality_flags is not None else 0.0
                ),
                "drop_ego_ratio": (
                    float(modality_flags[:, 2].mean().item()) if modality_flags is not None else 0.0
                ),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            append_csv_row(metrics_csv, row)

            if (global_step % args.log_every) == 0:
                print(
                    f"[train] epoch={epoch} step={global_step} "
                    f"loss={row['loss_total']:.4f} pred={row['loss_pred']:.4f} "
                    f"var={row['loss_var']:.4f} cov={row['loss_cov']:.4f} "
                    f"std_mean={row['std_mean']:.4f} std_min={row['std_min']:.4f} "
                    f"cos_p95={row['cos_p95']:.4f} "
                    f"drop(c,s,e)=({row['drop_cam_ratio']:.2f},{row['drop_scan_ratio']:.2f},{row['drop_ego_ratio']:.2f})"
                )
            global_step += 1

        val_metrics = evaluate(
            online_encoder=online_encoder,
            target_encoder=target_encoder,
            predictor=predictor,
            loader=val_loader,
            device=device,
            args=args,
        )
        val_row = {"epoch": epoch, **val_metrics}
        append_csv_row(val_csv_log, val_row)
        print(
            f"[val] epoch={epoch} loss={val_metrics['loss_total']:.4f} "
            f"pred={val_metrics['loss_pred']:.4f} var={val_metrics['loss_var']:.4f} "
            f"cov={val_metrics['loss_cov']:.4f} std_mean={val_metrics['std_mean']:.4f} "
            f"std_min={val_metrics['std_min']:.4f} cos_p95={val_metrics['cos_p95']:.4f}"
        )

        if epoch % args.save_every_epochs == 0:
            save_checkpoint(
                out_dir / f"checkpoint_epoch_{epoch:03d}.pt",
                epoch,
                online_encoder,
                target_encoder,
                predictor,
                optimizer,
                args,
            )

        if val_metrics["loss_total"] < best_val:
            best_val = val_metrics["loss_total"]
            save_checkpoint(
                out_dir / "best.pt",
                epoch,
                online_encoder,
                target_encoder,
                predictor,
                optimizer,
                args,
            )

    elapsed = time.time() - start_time
    summary = {
        "best_val_loss_total": best_val,
        "epochs": args.epochs,
        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "device": str(device),
        "elapsed_sec": elapsed,
        "metrics_train_csv": str(metrics_csv.resolve()),
        "metrics_val_csv": str(val_csv_log.resolve()),
        "best_ckpt": str((out_dir / "best.pt").resolve()),
    }
    with (out_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Training finished.")
    print(f"  elapsed_sec={elapsed:.1f}")
    print(f"  best_val_loss_total={best_val:.6f}")
    print(f"  out_dir={out_dir}")


if __name__ == "__main__":
    main()
