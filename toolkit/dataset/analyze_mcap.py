from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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
        nearest_abs_diffs_ns,
        parse_topic_meta,
        stamp_to_ns,
        summarize_diffs_ms,
    )
except ImportError:
    from common import (
        GNSS_MSGTYPE,
        IMAGE_MSGTYPE,
        IMU_MSGTYPE,
        SCAN_MSGTYPE,
        infer_single_topic,
        load_rosbag_metadata,
        nearest_abs_diffs_ns,
        parse_topic_meta,
        stamp_to_ns,
        summarize_diffs_ms,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze MCAP/rosbag2 contents and camera-centric sync quality."
    )
    parser.add_argument(
        "--bag-dir",
        type=Path,
        default=Path("data/data1"),
        help="Path to rosbag2 directory (containing metadata.yaml and *.mcap).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Path to metadata.yaml. Default: <bag-dir>/metadata.yaml",
    )
    parser.add_argument("--camera-topic", type=str, default=None)
    parser.add_argument("--scan-topic", type=str, default=None)
    parser.add_argument("--imu-topic", type=str, default=None)
    parser.add_argument("--gnss-topic", type=str, default=None)
    parser.add_argument("--scan-tol-ms", type=float, default=30.0)
    parser.add_argument("--imu-tol-ms", type=float, default=20.0)
    parser.add_argument("--gnss-tol-ms", type=float, default=100.0)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write analysis JSON.",
    )
    return parser.parse_args()


def collect_stamps_ns(bag_dir: Path, topics: set[str]) -> dict[str, np.ndarray]:
    stamps: dict[str, list[int]] = {topic: [] for topic in topics}
    with AnyReader([bag_dir]) as reader:
        selected_connections = [c for c in reader.connections if c.topic in topics]
        for conn, _, raw in reader.messages(connections=selected_connections):
            msg = reader.deserialize(raw, conn.msgtype)
            stamp_ns = stamp_to_ns(msg.header.stamp)
            stamps[conn.topic].append(stamp_ns)
    return {
        topic: np.asarray(values, dtype=np.int64)
        for topic, values in stamps.items()
    }


def ratio_within(diffs_ns: np.ndarray, tol_ms: float) -> float:
    if diffs_ns.size == 0:
        return float("nan")
    tol_ns = int(round(tol_ms * 1_000_000.0))
    return float(np.mean(diffs_ns <= tol_ns))


def hz_from_count_duration(count: int, duration_ns: int) -> float:
    if duration_ns <= 0:
        return float("nan")
    return float(count) / (duration_ns / 1_000_000_000.0)


def build_topic_summary(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    duration_ns = int(metadata["duration"]["nanoseconds"])
    summaries = []
    for topic in parse_topic_meta(metadata):
        summaries.append(
            {
                "name": topic.name,
                "msgtype": topic.msgtype,
                "message_count": topic.message_count,
                "hz_by_metadata_duration": hz_from_count_duration(
                    topic.message_count, duration_ns
                ),
            }
        )
    return summaries


def print_sync_line(name: str, summary: dict[str, Any], within_ratio: float, tol_ms: float) -> None:
    print(
        f"{name:<16} count={summary['count']:>5d} "
        f"mean={summary['mean_ms']:.3f}ms p95={summary['p95_ms']:.3f}ms "
        f"max={summary['max_ms']:.3f}ms within_{tol_ms:.1f}ms={within_ratio:.4f}"
    )


def main() -> None:
    args = parse_args()
    bag_dir = args.bag_dir
    metadata_path = args.metadata or (bag_dir / "metadata.yaml")

    if not bag_dir.exists():
        raise FileNotFoundError(f"Bag directory does not exist: {bag_dir}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.yaml does not exist: {metadata_path}")

    metadata = load_rosbag_metadata(metadata_path)
    topic_metas = parse_topic_meta(metadata)

    camera_topic = infer_single_topic(
        topic_metas, IMAGE_MSGTYPE, args.camera_topic, required=True
    )
    scan_topic = infer_single_topic(topic_metas, SCAN_MSGTYPE, args.scan_topic, required=True)
    imu_topic = infer_single_topic(topic_metas, IMU_MSGTYPE, args.imu_topic, required=True)
    gnss_topic = infer_single_topic(
        topic_metas, GNSS_MSGTYPE, args.gnss_topic, required=False
    )

    analysis_topics = {camera_topic, scan_topic, imu_topic}
    if gnss_topic:
        analysis_topics.add(gnss_topic)
    stamps = collect_stamps_ns(bag_dir, analysis_topics)

    cam_stamps = stamps[camera_topic]
    scan_diffs = nearest_abs_diffs_ns(cam_stamps, stamps[scan_topic])
    imu_diffs = nearest_abs_diffs_ns(cam_stamps, stamps[imu_topic])
    gnss_diffs = nearest_abs_diffs_ns(cam_stamps, stamps[gnss_topic]) if gnss_topic else np.empty((0,), dtype=np.int64)

    scan_summary = summarize_diffs_ms(scan_diffs)
    imu_summary = summarize_diffs_ms(imu_diffs)
    gnss_summary = summarize_diffs_ms(gnss_diffs) if gnss_topic else None

    scan_within = ratio_within(scan_diffs, args.scan_tol_ms)
    imu_within = ratio_within(imu_diffs, args.imu_tol_ms)
    gnss_within = ratio_within(gnss_diffs, args.gnss_tol_ms) if gnss_topic else float("nan")

    topic_summary = build_topic_summary(metadata)
    output = {
        "bag_dir": str(bag_dir.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "duration_sec": int(metadata["duration"]["nanoseconds"]) / 1_000_000_000.0,
        "topics": topic_summary,
        "resolved_topics": {
            "camera_topic": camera_topic,
            "scan_topic": scan_topic,
            "imu_topic": imu_topic,
            "gnss_topic": gnss_topic,
        },
        "sync": {
            "camera_to_scan": {
                **scan_summary,
                "within_tolerance_ratio": scan_within,
                "tolerance_ms": float(args.scan_tol_ms),
            },
            "camera_to_imu": {
                **imu_summary,
                "within_tolerance_ratio": imu_within,
                "tolerance_ms": float(args.imu_tol_ms),
            },
            "camera_to_gnss": (
                {
                    **gnss_summary,
                    "within_tolerance_ratio": gnss_within,
                    "tolerance_ms": float(args.gnss_tol_ms),
                }
                if gnss_topic
                else None
            ),
        },
    }

    print("Resolved topics:")
    print(f"  camera: {camera_topic}")
    print(f"  scan  : {scan_topic}")
    print(f"  imu   : {imu_topic}")
    print(f"  gnss  : {gnss_topic}")
    print("")
    print("Topic summary (metadata):")
    for topic in topic_summary:
        print(
            f"  {topic['name']:<36} {topic['msgtype']:<32} "
            f"count={topic['message_count']:>6d} hz={topic['hz_by_metadata_duration']:.3f}"
        )
    print("")
    print("Camera-centric sync:")
    print_sync_line("camera->scan", scan_summary, scan_within, args.scan_tol_ms)
    print_sync_line("camera->imu", imu_summary, imu_within, args.imu_tol_ms)
    if gnss_topic and gnss_summary is not None:
        print_sync_line("camera->gnss", gnss_summary, gnss_within, args.gnss_tol_ms)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        print("")
        print(f"Wrote analysis JSON: {args.output_json}")


if __name__ == "__main__":
    main()
