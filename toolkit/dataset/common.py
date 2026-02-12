from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

IMAGE_MSGTYPE = "sensor_msgs/msg/Image"
SCAN_MSGTYPE = "sensor_msgs/msg/LaserScan"
IMU_MSGTYPE = "sensor_msgs/msg/Imu"
GNSS_MSGTYPE = "sensor_msgs/msg/NavSatFix"


@dataclass(frozen=True)
class TopicMeta:
    name: str
    msgtype: str
    message_count: int


def load_rosbag_metadata(metadata_path: Path) -> dict[str, Any]:
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = yaml.safe_load(f)
    if not isinstance(metadata, dict) or "rosbag2_bagfile_information" not in metadata:
        raise ValueError(f"Invalid rosbag metadata: {metadata_path}")
    return metadata["rosbag2_bagfile_information"]


def parse_topic_meta(metadata: dict[str, Any]) -> list[TopicMeta]:
    topics = metadata.get("topics_with_message_count", [])
    parsed: list[TopicMeta] = []
    for topic in topics:
        topic_meta = topic["topic_metadata"]
        parsed.append(
            TopicMeta(
                name=topic_meta["name"],
                msgtype=topic_meta["type"],
                message_count=int(topic["message_count"]),
            )
        )
    return parsed


def infer_single_topic(
    topic_metas: list[TopicMeta],
    msgtype: str,
    explicit: str | None,
    *,
    required: bool,
) -> str | None:
    if explicit:
        return explicit
    candidates = [x.name for x in topic_metas if x.msgtype == msgtype]
    if not candidates:
        if required:
            raise ValueError(f"Could not infer topic for msgtype={msgtype}")
        return None
    if len(candidates) > 1:
        raise ValueError(
            f"Multiple candidates for msgtype={msgtype}. "
            f"Pass explicit topic. candidates={candidates}"
        )
    return candidates[0]


def stamp_to_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def nearest_index_and_diff_ns(stamps_ns: np.ndarray, target_ns: int) -> tuple[int | None, int]:
    if stamps_ns.size == 0:
        return None, 2**63 - 1

    idx = int(np.searchsorted(stamps_ns, target_ns))
    if idx == 0:
        best = 0
    elif idx >= stamps_ns.size:
        best = int(stamps_ns.size - 1)
    else:
        left = idx - 1
        right = idx
        if abs(int(stamps_ns[left]) - target_ns) <= abs(int(stamps_ns[right]) - target_ns):
            best = left
        else:
            best = right
    diff = abs(int(stamps_ns[best]) - target_ns)
    return best, diff


def nearest_abs_diffs_ns(ref_ns: np.ndarray, cand_ns: np.ndarray) -> np.ndarray:
    if ref_ns.size == 0 or cand_ns.size == 0:
        return np.empty((0,), dtype=np.int64)
    idx = np.searchsorted(cand_ns, ref_ns)
    right = np.clip(idx, 0, cand_ns.size - 1)
    left = np.clip(idx - 1, 0, cand_ns.size - 1)
    d_right = np.abs(cand_ns[right] - ref_ns)
    d_left = np.abs(cand_ns[left] - ref_ns)
    return np.minimum(d_left, d_right).astype(np.int64, copy=False)


def preprocess_scan(scan_msg: Any) -> tuple[np.ndarray, np.ndarray]:
    ranges = np.asarray(scan_msg.ranges, dtype=np.float32)
    range_min = float(scan_msg.range_min)
    range_max = float(scan_msg.range_max)
    finite = np.isfinite(ranges)
    in_range = (ranges >= range_min) & (ranges <= range_max)
    valid = finite & in_range

    filled = np.where(valid, ranges, np.float32(range_max))
    clipped = np.clip(filled, range_min, range_max)

    if range_max > 0:
        normalized = (clipped / range_max).astype(np.float32, copy=False)
    else:
        normalized = np.zeros_like(clipped, dtype=np.float32)

    mask = valid.astype(np.float32, copy=False)
    return normalized, mask


def summarize_diffs_ms(diffs_ns: np.ndarray) -> dict[str, float]:
    if diffs_ns.size == 0:
        return {
            "count": 0,
            "mean_ms": float("nan"),
            "p50_ms": float("nan"),
            "p95_ms": float("nan"),
            "p99_ms": float("nan"),
            "max_ms": float("nan"),
        }

    diffs_ms = diffs_ns.astype(np.float64) / 1_000_000.0
    return {
        "count": int(diffs_ns.size),
        "mean_ms": float(np.mean(diffs_ms)),
        "p50_ms": float(np.percentile(diffs_ms, 50)),
        "p95_ms": float(np.percentile(diffs_ms, 95)),
        "p99_ms": float(np.percentile(diffs_ms, 99)),
        "max_ms": float(np.max(diffs_ms)),
    }
