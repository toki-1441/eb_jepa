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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

try:
    from toolkit.train_t1.train_jepa_t1 import (
        MultiModalEncoder,
        apply_modality_dropout,
        batch_cosine_stats,
        build_loss,
        offdiag_abs_mean,
        sample_modality_flags,
        update_ema,
    )
except ImportError:
    from train_jepa_t1 import (
        MultiModalEncoder,
        apply_modality_dropout,
        batch_cosine_stats,
        build_loss,
        offdiag_abs_mean,
        sample_modality_flags,
        update_ema,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train JEPA Stage J3 with mixed deltas.")
    parser.add_argument(
        "--data-dirs",
        type=str,
        default="data/extracted_j3_d3,data/extracted_j3_d5",
        help="Comma-separated data directories aligned with --split-dirs and --deltas.",
    )
    parser.add_argument(
        "--split-dirs",
        type=str,
        default="data/splits/j3_d3,data/splits/j3_d5",
        help="Comma-separated split directories aligned with --data-dirs and --deltas.",
    )
    parser.add_argument(
        "--deltas",
        type=str,
        default="3,5",
        help="Comma-separated delta values, e.g. 3,5",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/jepa_j3_mix_d35"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--ema-m", type=float, default=0.99)
    parser.add_argument("--lambda-var", type=float, default=0.3)
    parser.add_argument("--lambda-cov", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--var-eps", type=float, default=1e-4)
    parser.add_argument("--delta-emb-dim", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every-epochs", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--lr-scheduler", choices=["none", "cosine"], default="cosine")
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="If >0, stop training when val loss_total does not improve for this many epochs.",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.0,
        help="Minimum absolute improvement in val loss_total to reset early-stop counter.",
    )
    parser.add_argument("--drop-p-cam", type=float, default=0.2)
    parser.add_argument("--drop-p-scan", type=float, default=0.2)
    parser.add_argument("--drop-p-ego", type=float, default=0.1)
    parser.add_argument(
        "--train-sampler",
        type=str,
        choices=["uniform", "weighted_hard"],
        default="uniform",
        help="Sampling strategy for train split.",
    )
    parser.add_argument(
        "--weight-delta5",
        type=float,
        default=1.0,
        help="Multiplicative weight for delta=5 samples in weighted_hard mode.",
    )
    parser.add_argument(
        "--weight-high-yaw",
        type=float,
        default=1.0,
        help="Multiplicative weight for high yaw-change samples in weighted_hard mode.",
    )
    parser.add_argument(
        "--weight-delta5-hard",
        type=float,
        default=1.0,
        help="Multiplicative weight for delta=5 hard samples in weighted_hard mode.",
    )
    parser.add_argument(
        "--high-yaw-quantile",
        type=float,
        default=0.8,
        help="Quantile threshold for high yaw-change masking.",
    )
    parser.add_argument(
        "--delta5-hard-quantile",
        type=float,
        default=0.8,
        help="Quantile threshold for delta=5 hardness masking.",
    )
    parser.add_argument("--use-modality-flags", dest="use_modality_flags", action="store_true")
    parser.add_argument("--no-modality-flags", dest="use_modality_flags", action="store_false")
    parser.set_defaults(use_modality_flags=True)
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


def parse_csv_paths(text: str) -> list[Path]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError("Expected at least one path.")
    return [Path(p) for p in parts]


def parse_int_list(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError("Expected at least one integer.")
    values = [int(p) for p in parts]
    if any(v <= 0 for v in values):
        raise ValueError(f"All deltas must be positive: {values}")
    return values


def load_split_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Split CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows in split CSV: {path}")
    return rows


@dataclass
class SampleRef:
    data_dir: Path
    sample_file: str
    delta: int


def build_refs(
    *,
    data_dirs: list[Path],
    split_dirs: list[Path],
    deltas: list[int],
    split_name: str,
) -> list[SampleRef]:
    refs: list[SampleRef] = []
    for data_dir, split_dir, delta in zip(data_dirs, split_dirs, deltas):
        rows = load_split_rows(split_dir / f"{split_name}.csv")
        for row in rows:
            refs.append(
                SampleRef(
                    data_dir=data_dir,
                    sample_file=row["sample_file"],
                    delta=int(delta),
                )
            )
    if not refs:
        raise RuntimeError(f"No samples in mixed split {split_name}.")
    return refs


class MixedDeltaNpzDataset(Dataset):
    def __init__(
        self,
        refs: list[SampleRef],
        *,
        high_yaw_flags: np.ndarray | None = None,
        delta5_hard_flags: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        self.refs = refs
        n = len(refs)
        self.high_yaw_flags = (
            np.asarray(high_yaw_flags, dtype=np.float32)
            if high_yaw_flags is not None
            else np.zeros((n,), dtype=np.float32)
        )
        self.delta5_hard_flags = (
            np.asarray(delta5_hard_flags, dtype=np.float32)
            if delta5_hard_flags is not None
            else np.zeros((n,), dtype=np.float32)
        )
        self.sample_weights = (
            np.asarray(sample_weights, dtype=np.float32)
            if sample_weights is not None
            else np.ones((n,), dtype=np.float32)
        )
        if not (
            len(self.high_yaw_flags) == n
            and len(self.delta5_hard_flags) == n
            and len(self.sample_weights) == n
        ):
            raise ValueError("Sampling metadata length mismatch with refs.")

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ref = self.refs[idx]
        sample_path = ref.data_dir / ref.sample_file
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
            "delta": torch.tensor(ref.delta, dtype=torch.long),
            "high_yaw_flag": torch.tensor(self.high_yaw_flags[idx], dtype=torch.float32),
            "delta5_hard_flag": torch.tensor(self.delta5_hard_flags[idx], dtype=torch.float32),
            "sample_weight": torch.tensor(self.sample_weights[idx], dtype=torch.float32),
        }


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    if sampler is not None:
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@dataclass
class SamplingProfile:
    delta_arr: np.ndarray
    yaw_delta_abs: np.ndarray
    scan_l1_change: np.ndarray
    img_abs_change: np.ndarray
    high_yaw_mask: np.ndarray
    delta5_hard_mask: np.ndarray
    weights: np.ndarray
    stats: dict[str, Any]


def _zscore(x: np.ndarray) -> np.ndarray:
    mu = float(np.mean(x))
    std = float(np.std(x)) + 1e-8
    return (x - mu) / std


def build_sampling_profile(refs: list[SampleRef], args: argparse.Namespace) -> SamplingProfile:
    n = len(refs)
    delta_arr = np.asarray([int(r.delta) for r in refs], dtype=np.int64)
    yaw_delta_abs = np.zeros((n,), dtype=np.float64)
    scan_l1_change = np.zeros((n,), dtype=np.float64)
    img_abs_change = np.zeros((n,), dtype=np.float64)

    for i, ref in enumerate(refs):
        p = ref.data_dir / ref.sample_file
        with np.load(p) as npz:
            ego_hist = np.asarray(npz["ego_hist"], dtype=np.float32)
            ego_t1 = np.asarray(npz["ego_t1"], dtype=np.float32)
            scan_hist = np.asarray(npz["scan_hist"], dtype=np.float32)
            scan_t1 = np.asarray(npz["scan_t1"], dtype=np.float32)
            img_hist = np.asarray(npz["img_hist"], dtype=np.float32)
            img_t1 = np.asarray(npz["img_t1"], dtype=np.float32)

            yaw_t = float(ego_hist[-1, 0]) if ego_hist.shape[1] >= 1 else 0.0
            yaw_t1 = float(ego_t1[0]) if ego_t1.shape[0] >= 1 else yaw_t
            yaw_delta_abs[i] = abs(yaw_t1 - yaw_t)
            scan_l1_change[i] = float(np.mean(np.abs(scan_t1 - scan_hist[-1])))
            img_abs_change[i] = abs(float(np.mean(img_t1)) - float(np.mean(img_hist[-1])))

    yaw_q = float(np.clip(args.high_yaw_quantile, 0.0, 1.0))
    hard_q = float(np.clip(args.delta5_hard_quantile, 0.0, 1.0))
    yaw_thr = float(np.quantile(yaw_delta_abs, yaw_q))
    high_yaw_mask = yaw_delta_abs >= yaw_thr

    is_delta5 = delta_arr == 5
    delta5_hard_mask = np.zeros((n,), dtype=bool)
    hard_thr = float("nan")
    if bool(np.any(is_delta5)):
        score = _zscore(yaw_delta_abs) + _zscore(scan_l1_change) + 0.5 * _zscore(img_abs_change)
        score_d5 = score[is_delta5]
        hard_thr = float(np.quantile(score_d5, hard_q))
        delta5_hard_mask[is_delta5] = score_d5 >= hard_thr

    weights = np.ones((n,), dtype=np.float64)
    weights[is_delta5] *= float(args.weight_delta5)
    weights[high_yaw_mask] *= float(args.weight_high_yaw)
    weights[delta5_hard_mask] *= float(args.weight_delta5_hard)
    weights = np.clip(weights, 1e-8, None)
    p = weights / np.sum(weights)

    stats: dict[str, Any] = {
        "n_samples": int(n),
        "high_yaw_quantile": yaw_q,
        "high_yaw_threshold": yaw_thr,
        "delta5_hard_quantile": hard_q,
        "delta5_hard_threshold": hard_thr,
        "weights": {
            "weight_delta5": float(args.weight_delta5),
            "weight_high_yaw": float(args.weight_high_yaw),
            "weight_delta5_hard": float(args.weight_delta5_hard),
        },
        "ratio_unweighted": {
            "delta5": float(np.mean(is_delta5.astype(np.float64))),
            "high_yaw": float(np.mean(high_yaw_mask.astype(np.float64))),
            "delta5_hard": float(np.mean(delta5_hard_mask.astype(np.float64))),
        },
        "ratio_weighted_expected": {
            "delta5": float(np.sum(p[is_delta5])),
            "high_yaw": float(np.sum(p[high_yaw_mask])),
            "delta5_hard": float(np.sum(p[delta5_hard_mask])),
        },
        "feature_summary": {
            "yaw_delta_abs_mean": float(np.mean(yaw_delta_abs)),
            "yaw_delta_abs_p80": float(np.quantile(yaw_delta_abs, 0.8)),
            "scan_l1_change_mean": float(np.mean(scan_l1_change)),
            "scan_l1_change_p80": float(np.quantile(scan_l1_change, 0.8)),
            "img_abs_change_mean": float(np.mean(img_abs_change)),
            "img_abs_change_p80": float(np.quantile(img_abs_change, 0.8)),
        },
    }
    return SamplingProfile(
        delta_arr=delta_arr,
        yaw_delta_abs=yaw_delta_abs,
        scan_l1_change=scan_l1_change,
        img_abs_change=img_abs_change,
        high_yaw_mask=high_yaw_mask,
        delta5_hard_mask=delta5_hard_mask,
        weights=weights,
        stats=stats,
    )


def build_weighted_sampler(weights: np.ndarray, seed: int) -> WeightedRandomSampler:
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights.astype(np.float64)),
        num_samples=int(weights.shape[0]),
        replacement=True,
        generator=gen,
    )


def save_sampling_artifacts(out_dir: Path, profile: SamplingProfile) -> None:
    np.savez_compressed(
        out_dir / "train_sampling_profile.npz",
        delta=profile.delta_arr.astype(np.int64),
        yaw_delta_abs=profile.yaw_delta_abs.astype(np.float32),
        scan_l1_change=profile.scan_l1_change.astype(np.float32),
        img_abs_change=profile.img_abs_change.astype(np.float32),
        high_yaw_mask=profile.high_yaw_mask.astype(np.uint8),
        delta5_hard_mask=profile.delta5_hard_mask.astype(np.uint8),
        sample_weight=profile.weights.astype(np.float32),
    )
    with (out_dir / "sampler_stats.json").open("w", encoding="utf-8") as f:
        json.dump(profile.stats, f, indent=2)


class DeltaPredictor(nn.Module):
    def __init__(self, latent_dim: int, delta_values: list[int], delta_emb_dim: int = 32) -> None:
        super().__init__()
        self.delta_values = sorted(set(int(x) for x in delta_values))
        self.max_delta = int(max(self.delta_values))
        self.delta_emb = nn.Embedding(self.max_delta + 1, delta_emb_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + delta_emb_dim, latent_dim),
            nn.SiLU(inplace=True),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor, delta_steps: torch.Tensor) -> torch.Tensor:
        if delta_steps.dtype != torch.long:
            delta_steps = delta_steps.long()
        if torch.any(delta_steps < 0) or torch.any(delta_steps > self.max_delta):
            raise ValueError("delta_steps out of embedding range.")
        delta_emb = self.delta_emb(delta_steps)
        return self.net(torch.cat([z, delta_emb], dim=1))


@dataclass
class EvalResult:
    scalar: dict[str, float]
    per_delta: dict[int, dict[str, float]]


def evaluate(
    online_encoder: MultiModalEncoder,
    target_encoder: MultiModalEncoder,
    predictor: DeltaPredictor,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    deltas: list[int],
) -> EvalResult:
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
    per_delta: dict[int, dict[str, float]] = {
        int(d): {"count": 0.0, "loss_pred_sum": 0.0, "cos_sum": 0.0} for d in deltas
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
            z_hat = predictor(z_t, batch["delta"])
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

            for d in deltas:
                mask = batch["delta"] == int(d)
                n_d = int(mask.sum().item())
                if n_d <= 0:
                    continue
                pred_d = z_hat[mask]
                tar_d = z_t1_target[mask]
                loss_pred_d = float(torch.mean((pred_d - tar_d) ** 2).item())
                cos_d = float(
                    torch.nn.functional.cosine_similarity(pred_d, tar_d, dim=1).mean().item()
                )
                per_delta[int(d)]["count"] += float(n_d)
                per_delta[int(d)]["loss_pred_sum"] += loss_pred_d * float(n_d)
                per_delta[int(d)]["cos_sum"] += cos_d * float(n_d)

            n_batches += 1

    if n_batches == 0:
        return EvalResult(
            scalar={k: float("nan") for k in totals},
            per_delta={int(d): {"count": 0.0, "loss_pred": float("nan"), "cos_mean": float("nan")} for d in deltas},
        )

    scalar = {k: v / n_batches for k, v in totals.items()}
    per_delta_out: dict[int, dict[str, float]] = {}
    for d in deltas:
        ent = per_delta[int(d)]
        c = ent["count"]
        per_delta_out[int(d)] = {
            "count": c,
            "loss_pred": (ent["loss_pred_sum"] / c) if c > 0 else float("nan"),
            "cos_mean": (ent["cos_sum"] / c) if c > 0 else float("nan"),
        }
    return EvalResult(scalar=scalar, per_delta=per_delta_out)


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


def save_checkpoint(
    path: Path,
    epoch: int,
    online_encoder: MultiModalEncoder,
    target_encoder: MultiModalEncoder,
    predictor: DeltaPredictor,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    deltas: list[int],
) -> None:
    ckpt = {
        "epoch": epoch,
        "online_encoder": online_encoder.state_dict(),
        "target_encoder": target_encoder.state_dict(),
        "predictor": predictor.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
        "delta_values": [int(d) for d in deltas],
    }
    torch.save(ckpt, path)


def main() -> None:
    args = parse_args()
    for name in ["drop_p_cam", "drop_p_scan", "drop_p_ego"]:
        p = float(getattr(args, name))
        if p < 0.0 or p > 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {p}")
    for name in ["weight_delta5", "weight_high_yaw", "weight_delta5_hard"]:
        w = float(getattr(args, name))
        if w <= 0.0:
            raise ValueError(f"{name} must be > 0, got {w}")
    for name in ["high_yaw_quantile", "delta5_hard_quantile"]:
        q = float(getattr(args, name))
        if q < 0.0 or q > 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {q}")

    data_dirs = parse_csv_paths(args.data_dirs)
    split_dirs = parse_csv_paths(args.split_dirs)
    deltas = parse_int_list(args.deltas)
    if not (len(data_dirs) == len(split_dirs) == len(deltas)):
        raise ValueError(
            "Lengths of --data-dirs, --split-dirs and --deltas must match. "
            f"Got {len(data_dirs)}, {len(split_dirs)}, {len(deltas)}."
        )

    set_seed(args.seed)
    device = choose_device(args.device)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_refs = build_refs(
        data_dirs=data_dirs,
        split_dirs=split_dirs,
        deltas=deltas,
        split_name="train",
    )
    val_refs = build_refs(
        data_dirs=data_dirs,
        split_dirs=split_dirs,
        deltas=deltas,
        split_name="val",
    )

    train_profile: SamplingProfile | None = None
    train_sampler: WeightedRandomSampler | None = None
    if args.train_sampler == "weighted_hard":
        print("Building weighted hard-sampling profile from train split...")
        train_profile = build_sampling_profile(train_refs, args)
        train_sampler = build_weighted_sampler(train_profile.weights, seed=args.seed)
        save_sampling_artifacts(out_dir, train_profile)

    train_set = MixedDeltaNpzDataset(
        train_refs,
        high_yaw_flags=(train_profile.high_yaw_mask.astype(np.float32) if train_profile is not None else None),
        delta5_hard_flags=(train_profile.delta5_hard_mask.astype(np.float32) if train_profile is not None else None),
        sample_weights=(train_profile.weights.astype(np.float32) if train_profile is not None else None),
    )
    val_set = MixedDeltaNpzDataset(val_refs)
    train_loader = make_loader(
        train_set,
        args.batch_size,
        shuffle=(train_sampler is None),
        num_workers=args.num_workers,
        sampler=train_sampler,
    )
    val_loader = make_loader(val_set, args.batch_size, shuffle=False, num_workers=args.num_workers)

    metrics_train_csv = out_dir / "metrics_train.csv"
    metrics_val_csv = out_dir / "metrics_val.csv"
    with (out_dir / "train_config.json").open("w", encoding="utf-8") as f:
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
    predictor = DeltaPredictor(
        latent_dim=args.latent_dim,
        delta_values=deltas,
        delta_emb_dim=args.delta_emb_dim,
    ).to(device)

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

    print("Stage J3 training started.")
    print(f"  device={device}")
    print(f"  train_samples={len(train_set)} val_samples={len(val_set)}")
    print(f"  deltas={deltas}")
    print(f"  use_modality_flags={args.use_modality_flags}")
    print(f"  train_sampler={args.train_sampler}")
    print(
        f"  modality_dropout(cam,scan,ego)=({args.drop_p_cam:.2f},{args.drop_p_scan:.2f},{args.drop_p_ego:.2f})"
    )
    if train_profile is not None:
        ru = train_profile.stats["ratio_unweighted"]
        rw = train_profile.stats["ratio_weighted_expected"]
        print(
            "  sampler ratio(unweighted): "
            f"delta5={ru['delta5']:.3f} high_yaw={ru['high_yaw']:.3f} delta5_hard={ru['delta5_hard']:.3f}"
        )
        print(
            "  sampler ratio(weighted_expected): "
            f"delta5={rw['delta5']:.3f} high_yaw={rw['high_yaw']:.3f} delta5_hard={rw['delta5_hard']:.3f}"
        )
    if args.early_stop_patience > 0:
        print(
            f"  early_stopping=on patience={args.early_stop_patience} min_delta={args.early_stop_min_delta:.6f}"
        )
    else:
        print("  early_stopping=off")

    best_val = math.inf
    best_epoch = 0
    epochs_ran = 0
    patience_count = 0
    global_step = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        epochs_ran = epoch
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
            z_hat = predictor(z_t, batch["delta"])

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

            row: dict[str, Any] = {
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
                "high_yaw_ratio": float(batch["high_yaw_flag"].mean().item()),
                "delta5_hard_ratio": float(batch["delta5_hard_flag"].mean().item()),
                "sample_weight_mean": float(batch["sample_weight"].mean().item()),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            for d in deltas:
                row[f"delta_{int(d)}_ratio"] = float((batch["delta"] == int(d)).float().mean().item())
            append_csv_row(metrics_train_csv, row)

            if global_step % args.log_every == 0:
                delta_ratio_text = " ".join(
                    [f"d{int(d)}={row[f'delta_{int(d)}_ratio']:.2f}" for d in deltas]
                )
                print(
                    f"[train] epoch={epoch} step={global_step} "
                    f"loss={row['loss_total']:.4f} pred={row['loss_pred']:.4f} "
                    f"std_min={row['std_min']:.4f} cos_p95={row['cos_p95']:.4f} "
                    f"{delta_ratio_text} "
                    f"hyw={row['high_yaw_ratio']:.2f} d5h={row['delta5_hard_ratio']:.2f}"
                )
            global_step += 1

        val_out = evaluate(
            online_encoder=online_encoder,
            target_encoder=target_encoder,
            predictor=predictor,
            loader=val_loader,
            device=device,
            args=args,
            deltas=deltas,
        )
        val_row: dict[str, Any] = {"epoch": epoch, **val_out.scalar}
        for d in deltas:
            val_row[f"loss_pred_d{int(d)}"] = val_out.per_delta[int(d)]["loss_pred"]
            val_row[f"cos_mean_d{int(d)}"] = val_out.per_delta[int(d)]["cos_mean"]
            val_row[f"count_d{int(d)}"] = val_out.per_delta[int(d)]["count"]
        append_csv_row(metrics_val_csv, val_row)

        delta_text = " ".join(
            [f"d{int(d)}_pred={val_row[f'loss_pred_d{int(d)}']:.4f}" for d in deltas]
        )
        print(
            f"[val] epoch={epoch} loss={val_row['loss_total']:.4f} pred={val_row['loss_pred']:.4f} "
            f"std_min={val_row['std_min']:.4f} cos_p95={val_row['cos_p95']:.4f} {delta_text}"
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
                deltas=deltas,
            )

        improved = val_row["loss_total"] < (best_val - args.early_stop_min_delta)
        if improved:
            best_val = val_row["loss_total"]
            best_epoch = int(epoch)
            patience_count = 0
            save_checkpoint(
                out_dir / "best.pt",
                epoch,
                online_encoder,
                target_encoder,
                predictor,
                optimizer,
                args,
                deltas=deltas,
            )
        else:
            if args.early_stop_patience > 0:
                patience_count += 1
                if patience_count >= args.early_stop_patience:
                    print(
                        f"Early stopping at epoch={epoch} "
                        f"(patience={args.early_stop_patience}, min_delta={args.early_stop_min_delta})"
                    )
                    break

    elapsed = time.time() - t_start
    summary = {
        "best_val_loss_total": best_val,
        "best_epoch": int(best_epoch),
        "epochs": int(args.epochs),
        "epochs_ran": int(epochs_ran),
        "early_stop_patience": int(args.early_stop_patience),
        "early_stop_min_delta": float(args.early_stop_min_delta),
        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "deltas": [int(d) for d in deltas],
        "device": str(device),
        "elapsed_sec": elapsed,
        "metrics_train_csv": str(metrics_train_csv.resolve()),
        "metrics_val_csv": str(metrics_val_csv.resolve()),
        "best_ckpt": str((out_dir / "best.pt").resolve()),
        "sampler_stats_json": str((out_dir / "sampler_stats.json").resolve())
        if (out_dir / "sampler_stats.json").exists()
        else None,
        "sampling_profile_npz": str((out_dir / "train_sampling_profile.npz").resolve())
        if (out_dir / "train_sampling_profile.npz").exists()
        else None,
    }
    with (out_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Stage J3 training finished.")
    print(f"  elapsed_sec={elapsed:.1f}")
    print(f"  best_val_loss_total={best_val:.6f}")
    print(f"  best_epoch={best_epoch}")
    print(f"  epochs_ran={epochs_ran}")
    print(f"  out_dir={out_dir}")


if __name__ == "__main__":
    main()
