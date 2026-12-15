"""A synthetic conveyor, camera and detector, so the pipeline runs without
hardware or a trained model.

The detector does not run a network. It reports the true items with the
kinds of errors a real detector makes on a belt: position noise, missed
items, duplicate boxes, an item split into two boxes, and low-confidence
false positives. That is enough to exercise the filters, the Modbus link and
the conveyor tracking end to end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .conveyor import BeltCalibration
from .detections import Detection, clip_depth

CLASS_BGR = np.array([
    (40, 160, 230), (60, 200, 60), (200, 80, 60), (220, 220, 220),
    (160, 60, 200), (40, 220, 220), (120, 120, 240),
], dtype=np.uint8)


@dataclass(frozen=True)
class SimItem:
    item_id: int
    class_id: int
    x_mm: float  # across the belt
    y0_mm: float  # along the belt, at t_spawn_ms
    t_spawn_ms: float
    size_x_mm: float
    size_y_mm: float
    height_mm: float


@dataclass(frozen=True)
class TruthBox:
    item: SimItem
    cx: int
    cy: int
    w: int
    h: int


class SyntheticConveyor:
    def __init__(
        self,
        calibration: BeltCalibration,
        belt_speed_mm_s: float = 250.0,
        image_size: tuple[int, int] = (640, 480),
        items_per_s: float = 1.2,
        min_gap_mm: float = 150.0,
        x_range_mm: tuple[float, float] = (160.0, 460.0),
        num_classes: int = 7,
        start_ms: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.cal = calibration
        self.speed = belt_speed_mm_s
        self.width, self.height = image_size
        self.rate = items_per_s
        self.min_gap_s = min_gap_mm / belt_speed_mm_s
        self.x_range = x_range_mm
        self.num_classes = num_classes
        self.rng = np.random.default_rng(seed)
        self.items: list[SimItem] = []
        self._next_spawn_ms = start_ms
        self._spawn_y = self.cal.to_belt(0, 0)[1] - 120.0  # just upstream of the image

    def _spawn_until(self, t_ms: float) -> None:
        while self._next_spawn_ms <= t_ms:
            length, width = self.rng.uniform(70, 110), self.rng.uniform(40, 65)
            if self.rng.random() < 0.5:
                length, width = width, length
            self.items.append(SimItem(
                item_id=len(self.items) + 1,
                class_id=int(self.rng.integers(self.num_classes)),
                x_mm=float(self.rng.uniform(*self.x_range)),
                y0_mm=self._spawn_y,
                t_spawn_ms=self._next_spawn_ms,
                size_x_mm=width, size_y_mm=length,
                height_mm=float(self.rng.uniform(30, 100)),
            ))
            gap_s = self.min_gap_s + self.rng.exponential(1.0 / self.rate)
            self._next_spawn_ms += 1000.0 * gap_s

    def position(self, item: SimItem, t_ms: float) -> tuple[float, float]:
        return item.x_mm, item.y0_mm + self.speed * (t_ms - item.t_spawn_ms) / 1000.0

    def _to_px(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        return (x_mm / self.cal.mm_per_px + self.cal.origin_px[0],
                y_mm / self.cal.mm_per_px + self.cal.origin_px[1])

    def render(self, t_ms: float) -> tuple[np.ndarray, np.ndarray, list[TruthBox]]:
        """Colour image, depth in mm, and the true box of every visible item."""
        self._spawn_until(t_ms)
        color = np.full((self.height, self.width, 3), 70, np.uint8)
        stripe = int(self.speed * t_ms / 1000.0 / self.cal.mm_per_px) % 40
        color[(np.arange(self.height) + 40 - stripe) % 40 < 3] = 85  # belt moves
        depth = np.full((self.height, self.width), self.cal.camera_to_belt_mm, np.float32)
        truth = []
        for item in self.items:
            cx, cy = self._to_px(*self.position(item, t_ms))
            w, h = item.size_x_mm / self.cal.mm_per_px, item.size_y_mm / self.cal.mm_per_px
            x0, y0 = int(cx - w / 2), int(cy - h / 2)
            x1, y1 = int(cx + w / 2), int(cy + h / 2)
            if x1 <= 0 or y1 <= 0 or x0 >= self.width or y0 >= self.height:
                continue
            sx, sy = slice(max(x0, 0), min(x1, self.width)), slice(max(y0, 0), min(y1, self.height))
            color[sy, sx] = CLASS_BGR[item.class_id % len(CLASS_BGR)]
            depth[sy, sx] = self.cal.camera_to_belt_mm - item.height_mm
            truth.append(TruthBox(item, int(cx), int(cy), int(w), int(h)))
        return color, depth, truth


class SyntheticCamera:
    """Looks like ``RealSenseCamera``: returns colour, clipped depth and a
    capture time on its own clock, which is offset from the host clock."""

    def __init__(self, conveyor: SyntheticConveyor, clock: Callable[[], float],
                 camera_clock_offset_ms: float = -7_200_000.0,
                 min_depth_mm: float = 100.0, max_depth_mm: float | None = None) -> None:
        self.conveyor = conveyor
        self.clock = clock
        self.offset_ms = camera_clock_offset_ms
        self.min_depth_mm = min_depth_mm
        self.max_depth_mm = max_depth_mm or conveyor.cal.camera_to_belt_mm - 10.0
        self.last_truth: list[TruthBox] = []
        self.last_host_time_ms = 0.0

    def read(self) -> tuple[np.ndarray, np.ndarray, float]:
        t = self.clock()
        color, depth, self.last_truth = self.conveyor.render(t)
        self.last_host_time_ms = t
        return color, clip_depth(depth, self.min_depth_mm, self.max_depth_mm), t + self.offset_ms


class SimulatedDetector:
    def __init__(self, camera: SyntheticCamera, seed: int = 1, jitter_px: float = 3.0,
                 p_miss: float = 0.05, p_duplicate: float = 0.3, p_split: float = 0.15,
                 false_positives_per_frame: float = 0.3) -> None:
        self.camera = camera
        self.rng = np.random.default_rng(seed)
        self.jitter = jitter_px
        self.p_miss, self.p_duplicate, self.p_split = p_miss, p_duplicate, p_split
        self.fp_rate = false_positives_per_frame

    def _box(self, cx, cy, w, h, class_id, conf) -> Detection:
        j = self.rng.normal(0, self.jitter, 4)
        return Detection(int(cx + j[0]), int(cy + j[1]), max(4, int(w + j[2])),
                         max(4, int(h + j[3])), class_id, float(np.clip(conf, 0, 1)))

    def detect(self, color_image: np.ndarray) -> list[Detection]:
        out: list[Detection] = []
        for t in self.camera.last_truth:
            if self.rng.random() < self.p_miss:
                continue
            conf = self.rng.uniform(0.7, 0.99)
            if self.rng.random() < self.p_split:  # two halves, little overlap
                if t.h >= t.w:
                    out.append(self._box(t.cx, t.cy - t.h / 4, t.w, t.h / 2, t.item.class_id, conf))
                    out.append(self._box(t.cx, t.cy + t.h / 4, t.w, t.h / 2, t.item.class_id, conf - 0.1))
                else:
                    out.append(self._box(t.cx - t.w / 4, t.cy, t.w / 2, t.h, t.item.class_id, conf))
                    out.append(self._box(t.cx + t.w / 4, t.cy, t.w / 2, t.h, t.item.class_id, conf - 0.1))
                continue
            out.append(self._box(t.cx, t.cy, t.w, t.h, t.item.class_id, conf))
            if self.rng.random() < self.p_duplicate:  # a second, overlapping box
                out.append(self._box(t.cx + 4, t.cy - 3, t.w * 0.9, t.h * 0.95,
                                     t.item.class_id, conf - 0.15))
        h, w = color_image.shape[:2]
        for _ in range(self.rng.poisson(self.fp_rate)):
            out.append(Detection(int(self.rng.uniform(0, w)), int(self.rng.uniform(0, h)),
                                 40, 40, int(self.rng.integers(7)), float(self.rng.uniform(0.1, 0.4))))
        return out
