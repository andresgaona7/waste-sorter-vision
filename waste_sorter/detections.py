"""Detection records and the filters that turn raw YOLO output into one
clean detection per item.

Pipeline (see ``filter_detections``):

1. confidence threshold on the raw network output
2. non-maximum suppression (overlapping boxes on the same item)
3. workspace: keep only items inside the part of the image the robot serves
4. per-class confidence threshold (some classes need more certainty)
5. minimum distance between centres (split detections of one item)
6. keep the most confident ``max_objects`` (the Modbus message has room for 10)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One detected item, in image pixels."""

    cx: int  # box centre, pixels
    cy: int
    w: int  # box size, pixels
    h: int
    class_id: int
    confidence: float  # 0..1
    depth_mm: float = 0.0  # camera-to-item distance, 0 when unknown

    @property
    def left(self) -> int:
        return int(self.cx - self.w // 2)

    @property
    def top(self) -> int:
        return int(self.cy - self.h // 2)


@dataclass(frozen=True)
class Workspace:
    """Rectangle of the image (pixels) that the robot can serve.
    The bounds are exclusive, as in the original code."""

    x_min: int = 125
    x_max: int = 500
    y_min: int = 0
    y_max: int = 480

    def contains(self, d: Detection) -> bool:
        return self.x_min < d.cx < self.x_max and self.y_min < d.cy < self.y_max


@dataclass
class FilterConfig:
    min_confidence: float = 0.25
    nms_iou: float = 0.2
    workspace: Workspace = field(default_factory=Workspace)
    # One threshold per class id (0..1). Classes without an entry are dropped.
    class_thresholds: list[float] = field(default_factory=lambda: [0.5] * 7)
    # More than half the longest item, less than the gap between items.
    min_center_distance_px: float = 70.0
    max_objects: int = 10


def parse_yolo_output(
    rows: np.ndarray, image_width: int, image_height: int, min_confidence: float
) -> list[Detection]:
    """Turn YOLO (Darknet) output rows into detections.

    Each row is ``[cx, cy, w, h, objectness, score_0, score_1, ...]`` with the
    box normalised to 0..1. As in the deployed code, the confidence is the best
    class score.
    """
    rows = np.asarray(rows, dtype=np.float32)
    if rows.size == 0:
        return []
    rows = rows.reshape(-1, rows.shape[-1])
    scores = rows[:, 5:]
    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(len(rows)), class_ids]
    keep = confidences > min_confidence
    scale = np.array([image_width, image_height, image_width, image_height], dtype=np.float32)
    boxes = rows[keep, :4] * scale
    return [
        Detection(int(cx), int(cy), int(w), int(h), int(c), float(conf))
        for (cx, cy, w, h), c, conf in zip(boxes, class_ids[keep], confidences[keep])
    ]


def iou(a: Detection, b: Detection) -> float:
    ax0, ay0, bx0, by0 = a.left, a.top, b.left, b.top
    ix = max(0, min(ax0 + a.w, bx0 + b.w) - max(ax0, bx0))
    iy = max(0, min(ay0 + a.h, by0 + b.h) - max(ay0, by0))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def non_max_suppression(dets: Sequence[Detection], iou_threshold: float) -> list[Detection]:
    """Greedy NMS: keep the most confident box, drop boxes that overlap it by
    more than ``iou_threshold``, repeat. Same rule as ``cv2.dnn.NMSBoxes``,
    written out so the core logic only needs numpy."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda d: d.confidence, reverse=True):
        if all(iou(d, k) <= iou_threshold for k in kept):
            kept.append(d)
    return kept


def passes_class_threshold(d: Detection, thresholds: Sequence[float]) -> bool:
    return 0 <= d.class_id < len(thresholds) and d.confidence >= thresholds[d.class_id]


def min_distance_filter(dets: Sequence[Detection], min_distance_px: float) -> list[Detection]:
    """Keep the most confident detection and drop any other whose centre is
    closer than ``min_distance_px``.

    NMS misses one common failure: the network sees two halves of a long item
    as two boxes that barely overlap. Their centres are still close together,
    so this filter sends that item to the robot once. The cost is that two real
    items closer than the limit count as one. So the limit must be more than
    half the longest item (the distance between the halves' centres) and less
    than the smallest gap between items on the belt.
    """
    kept: list[Detection] = []
    limit2 = min_distance_px**2
    for d in sorted(dets, key=lambda d: d.confidence, reverse=True):
        if all((d.cx - k.cx) ** 2 + (d.cy - k.cy) ** 2 >= limit2 for k in kept):
            kept.append(d)
    return kept


def clip_depth(depth_mm: np.ndarray, min_mm: float, max_mm: float) -> np.ndarray:
    """Zero out depth outside ``(min_mm, max_mm]``.

    With ``max_mm`` set just above the items and below the belt, the belt
    reads as 0, so the mean of the non-zero pixels in a box is the depth of the
    item alone."""
    return np.where((depth_mm > max_mm) | (depth_mm <= min_mm), 0, depth_mm)


def box_depth(depth_mm: np.ndarray, d: Detection) -> float:
    """Mean of the non-zero depth pixels inside the box, or 0 if none."""
    height, width = depth_mm.shape[:2]
    x0, y0 = max(d.left, 0), max(d.top, 0)
    x1, y1 = min(d.left + d.w, width), min(d.top + d.h, height)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    patch = depth_mm[y0:y1, x0:x1]
    valid = patch[patch > 0]
    return float(valid.mean()) if valid.size else 0.0


def filter_detections(
    candidates: Iterable[Detection],
    cfg: FilterConfig,
    depth_mm: np.ndarray | None = None,
) -> list[Detection]:
    """Run the full filter chain and attach depth to the survivors."""
    dets = [d for d in candidates if d.confidence > cfg.min_confidence]
    dets = non_max_suppression(dets, cfg.nms_iou)
    dets = [d for d in dets if cfg.workspace.contains(d)]
    dets = [d for d in dets if passes_class_threshold(d, cfg.class_thresholds)]
    dets = min_distance_filter(dets, cfg.min_center_distance_px)
    dets = sorted(dets, key=lambda d: d.confidence, reverse=True)[: cfg.max_objects]
    if depth_mm is not None:
        dets = [replace(d, depth_mm=box_depth(depth_mm, d)) for d in dets]
    return dets
