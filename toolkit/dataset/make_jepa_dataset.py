from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from rosbags.highlevel import AnyReader

try:
    from .common import (
        GNSS_MSGTYPE,
        IMAGE_MSGTYPE,
        IMU_MSGTYPE,
        SCAN_MSGTYPE,
        infer_single_topic,
        load_rosbag_metadata,
        nearest_index_and_diff_ns,
        parse_topic_meta,
        preprocess_scan,
        stamp_to_ns,
    )
except ImportError:
    from common import (
        GNSS_MSGTYPE,
        IMAGE_MSGTYPE,
        IMU_MSGTYPE,
        SCAN_MSGTYPE,
        infer_single_topic,
        load_rosbag_metadata,
        nearest_index_and_diff_ns,
        parse_topic_meta,
        preprocess_scan,
        stamp_to_ns,
    )


@dataclass
class TopicTrack:
    stamps_ns: np.ndarray
    values: list[np.ndarray]


@dataclass
class FrameSample:
    stamp_ns: int
    img: np.ndarray
    scan: np.ndarray | None
    scan_mask: np.ndarray | None
    ego: np.ndarray | None
    gnss: np.ndarray
    gnss_valid: bool
    sync_ok: bool
    scan_diff_ns: int
    imu_diff_ns: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create JEPA pretraining dataset from rosbag2 MCAP without ROS2 runtime."
    )
    parser.add_argument("--bag-dir", type=Path, default=Path("data/data1"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Path to metadata.yaml. Default: <bag-dir>/metadata.yaml",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--camera-topic", type=str, default=None)
    parser.add_argument("--scan-topic", type=str, default=None)
    parser.add_argument("--imu-topic", type=str, default=None)
    parser.add_argument("--gnss-topic", type=str, default=None)
    parser.add_argument("--history-len", type=int, default=5)
    parser.add_argument("--delta", type=int, default=1)
    parser.add_argument("--image-width", type=int, default=320)
    parser.add_argument("--image-height", type=int, default=180)
    parser.add_argument("--scan-tol-ms", type=float, default=30.0)
    parser.add_argument("--imu-tol-ms", type=float, default=20.0)
    parser.add_argument("--gnss-tol-ms", type=float, default=100.0)
    parser.add_argument(
        "--expected-dt-ms",
        type=float,
        default=100.0,
        help="Expected camera frame interval in milliseconds.",
    )
    parser.add_argument(
        "--dt-tol-ms",
        type=float,
        default=40.0,
        help="Allowed absolute deviation from expected camera interval (ms).",
    )
    parser.add_argument(
        "--relax-window-sync",
        action="store_true",
        help=(
            "For delta>1 sampling, require sync only for history frames and target frame. "
            "Intermediate frames between t and t+delta can be unsynced."
        ),
    )
    parser.add_argument(
        "--target-gap-tol-ms",
        type=float,
        default=None,
        help=(
            "Tolerance for target gap check |(t+delta)-t - delta*expected_dt| in ms. "
            "Default: dt_tol_ms * delta."
        ),
    )
    parser.set_defaults(imagenet_norm=True)
    parser.add_argument(
        "--no-imagenet-norm",
        dest="imagenet_norm",
        action="store_false",
        help="Disable ImageNet mean/std normalization after image resize.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report-every", type=int, default=200)
    return parser.parse_args()


def preprocess_image(
    image_msg: Any,
    target_width: int,
    target_height: int,
    *,
    imagenet_norm: bool,
) -> np.ndarray:
    encoding = str(image_msg.encoding).lower()
    if encoding not in {"bgr8", "rgb8"}:
        raise ValueError(f"Unsupported image encoding: {image_msg.encoding}")

    channels = 3
    raw = np.asarray(image_msg.data, dtype=np.uint8)
    step = int(image_msg.step)
    height = int(image_msg.height)
    width = int(image_msg.width)
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image shape: {height}x{width}")
    if step <= 0:
        step = width * channels
    expected_size = height * step
    if raw.size != expected_size:
        raise ValueError(
            f"Unexpected image buffer length: {raw.size} expected={expected_size}"
        )

    row_major = raw.reshape(height, step)
    valid_bytes_per_row = width * channels
    image = row_major[:, :valid_bytes_per_row].reshape(height, width, channels)
    if encoding == "bgr8":
        image = image[:, :, ::-1]

    resized = cv2.resize(
        image, (target_width, target_height), interpolation=cv2.INTER_AREA
    )
    image_f32 = resized.astype(np.float32) / 255.0
    if imagenet_norm:
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[None, None, :]
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[None, None, :]
        image_f32 = (image_f32 - mean) / std
    chw = np.transpose(image_f32, (2, 0, 1)).astype(np.float32, copy=False)
    return chw


def imu_to_ego(imu_msg: Any) -> np.ndarray:
    yaw_rate = float(imu_msg.angular_velocity.z)
    ax = float(imu_msg.linear_acceleration.x)
    ay = float(imu_msg.linear_acceleration.y)
    return np.asarray([yaw_rate, ax, ay], dtype=np.float32)


def gnss_to_array(gnss_msg: Any) -> np.ndarray:
    return np.asarray(
        [float(gnss_msg.latitude), float(gnss_msg.longitude), float(gnss_msg.altitude)],
        dtype=np.float64,
    )


def sort_topic_track(stamps: list[int], values: list[np.ndarray]) -> TopicTrack:
    if not stamps:
        return TopicTrack(stamps_ns=np.empty((0,), dtype=np.int64), values=[])
    order = np.argsort(np.asarray(stamps, dtype=np.int64))
    sorted_stamps = np.asarray(stamps, dtype=np.int64)[order]
    sorted_values = [values[int(i)] for i in order]
    return TopicTrack(stamps_ns=sorted_stamps, values=sorted_values)


def load_aux_tracks(
    bag_dir: Path,
    *,
    scan_topic: str,
    imu_topic: str,
    gnss_topic: str | None,
) -> tuple[TopicTrack, TopicTrack, TopicTrack | None]:
    scan_stamps: list[int] = []
    scan_values: list[np.ndarray] = []
    scan_masks: list[np.ndarray] = []
    imu_stamps: list[int] = []
    imu_values: list[np.ndarray] = []
    gnss_stamps: list[int] = []
    gnss_values: list[np.ndarray] = []

    needed_topics = {scan_topic, imu_topic}
    if gnss_topic:
        needed_topics.add(gnss_topic)

    with AnyReader([bag_dir]) as reader:
        selected_connections = [c for c in reader.connections if c.topic in needed_topics]
        for conn, _, raw in reader.messages(connections=selected_connections):
            msg = reader.deserialize(raw, conn.msgtype)
            stamp_ns = stamp_to_ns(msg.header.stamp)
            if conn.topic == scan_topic:
                scan_norm, scan_mask = preprocess_scan(msg)
                scan_stamps.append(stamp_ns)
                scan_values.append(scan_norm)
                scan_masks.append(scan_mask)
            elif conn.topic == imu_topic:
                imu_stamps.append(stamp_ns)
                imu_values.append(imu_to_ego(msg))
            elif gnss_topic and conn.topic == gnss_topic:
                gnss_stamps.append(stamp_ns)
                gnss_values.append(gnss_to_array(msg))

    scan_track = sort_topic_track(
        scan_stamps,
        [
            np.stack([scan_values[i], scan_masks[i]], axis=0).astype(np.float32, copy=False)
            for i in range(len(scan_values))
        ],
    )
    imu_track = sort_topic_track(imu_stamps, imu_values)
    gnss_track = sort_topic_track(gnss_stamps, gnss_values) if gnss_topic else None
    return scan_track, imu_track, gnss_track


def prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob("sample_*.npz"))
    if existing and not overwrite:
        raise FileExistsError(
            f"{output_dir} already contains {len(existing)} sample_*.npz files. "
            "Use --overwrite to replace."
        )
    if overwrite:
        for p in existing:
            p.unlink()
        for aux in ["index.csv", "dataset_summary.json"]:
            aux_path = output_dir / aux
            if aux_path.exists():
                aux_path.unlink()


def save_sample_npz(
    sample_path: Path,
    history: list[FrameSample],
    target: FrameSample,
) -> None:
    img_hist = np.stack([x.img for x in history], axis=0).astype(np.float32, copy=False)
    scan_hist = np.stack([x.scan for x in history], axis=0).astype(np.float32, copy=False)
    scan_mask_hist = np.stack([x.scan_mask for x in history], axis=0).astype(
        np.float32, copy=False
    )
    ego_hist = np.stack([x.ego for x in history], axis=0).astype(np.float32, copy=False)
    gnss_hist = np.stack([x.gnss for x in history], axis=0).astype(np.float64, copy=False)
    gnss_valid_hist = np.asarray([x.gnss_valid for x in history], dtype=np.uint8)

    np.savez_compressed(
        sample_path,
        img_hist=img_hist,
        scan_hist=scan_hist,
        scan_mask_hist=scan_mask_hist,
        ego_hist=ego_hist,
        img_t1=target.img.astype(np.float32, copy=False),
        scan_t1=target.scan.astype(np.float32, copy=False),
        scan_mask_t1=target.scan_mask.astype(np.float32, copy=False),
        ego_t1=target.ego.astype(np.float32, copy=False),
        stamp_t=np.int64(history[-1].stamp_ns),
        stamp_t1=np.int64(target.stamp_ns),
        gnss_hist=gnss_hist,
        gnss_valid_hist=gnss_valid_hist,
        gnss_t1=target.gnss.astype(np.float64, copy=False),
        gnss_valid_t1=np.uint8(target.gnss_valid),
    )


def main() -> None:
    args = parse_args()
    if args.history_len <= 0:
        raise ValueError("--history-len must be positive.")
    if args.delta <= 0:
        raise ValueError("--delta must be positive.")
    if args.target_gap_tol_ms is not None and args.target_gap_tol_ms < 0:
        raise ValueError("--target-gap-tol-ms must be non-negative.")

    bag_dir = args.bag_dir
    metadata_path = args.metadata or (bag_dir / "metadata.yaml")
    if not bag_dir.exists():
        raise FileNotFoundError(f"Bag directory does not exist: {bag_dir}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.yaml not found: {metadata_path}")

    metadata = load_rosbag_metadata(metadata_path)
    topic_metas = parse_topic_meta(metadata)

    camera_topic = infer_single_topic(topic_metas, IMAGE_MSGTYPE, args.camera_topic, required=True)
    scan_topic = infer_single_topic(topic_metas, SCAN_MSGTYPE, args.scan_topic, required=True)
    imu_topic = infer_single_topic(topic_metas, IMU_MSGTYPE, args.imu_topic, required=True)
    gnss_topic = infer_single_topic(topic_metas, GNSS_MSGTYPE, args.gnss_topic, required=False)

    prepare_output_dir(args.output_dir, args.overwrite)

    print("Resolved topics:")
    print(f"  camera: {camera_topic}")
    print(f"  scan  : {scan_topic}")
    print(f"  imu   : {imu_topic}")
    print(f"  gnss  : {gnss_topic}")
    print("")
    print("Loading auxiliary tracks (scan/imu/gnss)...")
    scan_track, imu_track, gnss_track = load_aux_tracks(
        bag_dir, scan_topic=scan_topic, imu_topic=imu_topic, gnss_topic=gnss_topic
    )

    if scan_track.stamps_ns.size == 0:
        raise RuntimeError("No scan messages loaded.")
    if imu_track.stamps_ns.size == 0:
        raise RuntimeError("No imu messages loaded.")

    scan_dim = int(scan_track.values[0].shape[-1])
    if any(int(x.shape[-1]) != scan_dim for x in scan_track.values):
        raise RuntimeError("LaserScan dimensionality is not constant across messages.")

    print(
        f"Loaded scan={scan_track.stamps_ns.size}, imu={imu_track.stamps_ns.size}, "
        f"gnss={0 if gnss_track is None else gnss_track.stamps_ns.size}, scan_dim={scan_dim}"
    )

    scan_tol_ns = int(round(args.scan_tol_ms * 1_000_000.0))
    imu_tol_ns = int(round(args.imu_tol_ms * 1_000_000.0))
    gnss_tol_ns = int(round(args.gnss_tol_ms * 1_000_000.0))

    window_size = args.history_len + args.delta
    window: deque[FrameSample] = deque(maxlen=window_size)

    stats: dict[str, int] = {
        "camera_frames_total": 0,
        "camera_frames_decode_error": 0,
        "camera_frames_sync_ok": 0,
        "camera_frames_sync_fail": 0,
        "sample_windows_checked": 0,
        "sample_windows_sync_fail": 0,
        "sample_windows_dt_fail": 0,
        "samples_written": 0,
    }

    scan_diffs_ms: list[float] = []
    imu_diffs_ms: list[float] = []
    gnss_diffs_ms: list[float] = []
    index_rows: list[tuple[str, int, int]] = []

    with AnyReader([bag_dir]) as reader:
        camera_conns = [c for c in reader.connections if c.topic == camera_topic]
        if not camera_conns:
            raise RuntimeError(f"Camera topic not found in bag: {camera_topic}")

        for conn, _, raw in reader.messages(connections=camera_conns):
            stats["camera_frames_total"] += 1
            try:
                msg = reader.deserialize(raw, conn.msgtype)
                cam_stamp_ns = stamp_to_ns(msg.header.stamp)
                img = preprocess_image(
                    msg,
                    target_width=args.image_width,
                    target_height=args.image_height,
                    imagenet_norm=args.imagenet_norm,
                )
            except Exception:
                stats["camera_frames_decode_error"] += 1
                continue

            scan_idx, scan_diff_ns = nearest_index_and_diff_ns(scan_track.stamps_ns, cam_stamp_ns)
            imu_idx, imu_diff_ns = nearest_index_and_diff_ns(imu_track.stamps_ns, cam_stamp_ns)
            scan_ok = scan_idx is not None and scan_diff_ns <= scan_tol_ns
            imu_ok = imu_idx is not None and imu_diff_ns <= imu_tol_ns
            sync_ok = bool(scan_ok and imu_ok)

            if sync_ok:
                scan_pair = scan_track.values[int(scan_idx)]
                scan_norm = scan_pair[0]
                scan_mask = scan_pair[1]
                ego = imu_track.values[int(imu_idx)]
                stats["camera_frames_sync_ok"] += 1
                scan_diffs_ms.append(scan_diff_ns / 1_000_000.0)
                imu_diffs_ms.append(imu_diff_ns / 1_000_000.0)
            else:
                scan_norm = None
                scan_mask = None
                ego = None
                stats["camera_frames_sync_fail"] += 1

            if gnss_track is None:
                gnss = np.asarray([np.nan, np.nan, np.nan], dtype=np.float64)
                gnss_valid = False
            else:
                gnss_idx, gnss_diff_ns = nearest_index_and_diff_ns(
                    gnss_track.stamps_ns, cam_stamp_ns
                )
                if gnss_idx is not None and gnss_diff_ns <= gnss_tol_ns:
                    gnss = gnss_track.values[int(gnss_idx)]
                    gnss_valid = True
                    gnss_diffs_ms.append(gnss_diff_ns / 1_000_000.0)
                else:
                    gnss = np.asarray([np.nan, np.nan, np.nan], dtype=np.float64)
                    gnss_valid = False

            window.append(
                FrameSample(
                    stamp_ns=cam_stamp_ns,
                    img=img,
                    scan=scan_norm,
                    scan_mask=scan_mask,
                    ego=ego,
                    gnss=gnss,
                    gnss_valid=gnss_valid,
                    sync_ok=sync_ok,
                    scan_diff_ns=scan_diff_ns,
                    imu_diff_ns=imu_diff_ns,
                )
            )

            if len(window) < window_size:
                continue

            stats["sample_windows_checked"] += 1
            window_list = list(window)
            history = window_list[: args.history_len]
            target = window_list[-1]

            if args.relax_window_sync:
                if not (all(frame.sync_ok for frame in history) and target.sync_ok):
                    stats["sample_windows_sync_fail"] += 1
                    continue
            else:
                if not all(frame.sync_ok for frame in window_list):
                    stats["sample_windows_sync_fail"] += 1
                    continue

            if args.expected_dt_ms > 0 and args.dt_tol_ms >= 0:
                history_stamps_ns = np.asarray([f.stamp_ns for f in history], dtype=np.int64)
                history_gap_ms = np.diff(history_stamps_ns).astype(np.float64) / 1_000_000.0
                if np.any(np.abs(history_gap_ms - args.expected_dt_ms) > args.dt_tol_ms):
                    stats["sample_windows_dt_fail"] += 1
                    continue

                gap_tol_ms = (
                    float(args.target_gap_tol_ms)
                    if args.target_gap_tol_ms is not None
                    else float(args.dt_tol_ms) * float(args.delta)
                )
                expected_target_gap_ms = float(args.expected_dt_ms) * float(args.delta)
                target_gap_ms = (target.stamp_ns - history[-1].stamp_ns) / 1_000_000.0
                if abs(target_gap_ms - expected_target_gap_ms) > gap_tol_ms:
                    stats["sample_windows_dt_fail"] += 1
                    continue

            sample_id = stats["samples_written"] + 1
            sample_path = args.output_dir / f"sample_{sample_id:06d}.npz"
            save_sample_npz(sample_path, history, target)

            index_rows.append((sample_path.name, history[-1].stamp_ns, target.stamp_ns))
            stats["samples_written"] += 1

            if args.report_every > 0 and stats["samples_written"] % args.report_every == 0:
                print(
                    f"written={stats['samples_written']} "
                    f"checked={stats['sample_windows_checked']} "
                    f"sync_fail_windows={stats['sample_windows_sync_fail']}"
                )

            if args.max_samples is not None and stats["samples_written"] >= args.max_samples:
                break

    index_path = args.output_dir / "index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_file", "stamp_t_ns", "stamp_t1_ns"])
        writer.writerows(index_rows)

    def safe_stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {"mean_ms": float("nan"), "p95_ms": float("nan"), "max_ms": float("nan")}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean_ms": float(np.mean(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(np.max(arr)),
        }

    summary = {
        "bag_dir": str(bag_dir.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "topics": {
            "camera_topic": camera_topic,
            "scan_topic": scan_topic,
            "imu_topic": imu_topic,
            "gnss_topic": gnss_topic,
        },
        "params": {
            "history_len": int(args.history_len),
            "delta": int(args.delta),
            "image_width": int(args.image_width),
            "image_height": int(args.image_height),
            "scan_tol_ms": float(args.scan_tol_ms),
            "imu_tol_ms": float(args.imu_tol_ms),
            "gnss_tol_ms": float(args.gnss_tol_ms),
            "expected_dt_ms": float(args.expected_dt_ms),
            "dt_tol_ms": float(args.dt_tol_ms),
            "relax_window_sync": bool(args.relax_window_sync),
            "target_gap_tol_ms": (
                None if args.target_gap_tol_ms is None else float(args.target_gap_tol_ms)
            ),
            "imagenet_norm": bool(args.imagenet_norm),
            "scan_dim": int(scan_dim),
            "ego_dim": 3,
        },
        "stats": stats,
        "sync_stats_ms": {
            "camera_to_scan": safe_stats(scan_diffs_ms),
            "camera_to_imu": safe_stats(imu_diffs_ms),
            "camera_to_gnss": safe_stats(gnss_diffs_ms),
        },
    }

    summary_path = args.output_dir / "dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("")
    print("Dataset generation finished.")
    print(f"  samples_written         : {stats['samples_written']}")
    print(f"  camera_frames_total     : {stats['camera_frames_total']}")
    print(f"  camera_frames_sync_ok   : {stats['camera_frames_sync_ok']}")
    print(f"  camera_frames_sync_fail : {stats['camera_frames_sync_fail']}")
    print(f"  sample_windows_checked  : {stats['sample_windows_checked']}")
    print(f"  sample_windows_sync_fail: {stats['sample_windows_sync_fail']}")
    print(f"  index                   : {index_path}")
    print(f"  summary                 : {summary_path}")


if __name__ == "__main__":
    main()
