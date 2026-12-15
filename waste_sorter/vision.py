"""The vision side: detect, filter, measure depth, timestamp, send.

One call to ``VisionModule.process`` handles one camera frame. ``poll_motion``
reads what the motion side wrote back: per-class confidence overrides, and
the acknowledgement of a pick, which triggers saving that frame for review.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from . import modbus_layout as ml
from .detections import Detection, FilterConfig, filter_detections
from .links import RegisterLink


class Detector(Protocol):
    def detect(self, color_image: np.ndarray) -> list[Detection]:
        """Raw candidates, before any filtering."""


@dataclass
class SavedFrame:
    capture_time_ms: float
    color: np.ndarray
    detections: list[Detection]


class FrameBuffer:
    """The last ``size`` processed frames, found by capture timestamp.

    The motion side acknowledges a pick with the capture time of the frame
    the item came from, often several frames later; the buffer still holds it."""

    def __init__(self, size: int = 20) -> None:
        self._frames: deque[SavedFrame] = deque(maxlen=size)

    def add(self, frame: SavedFrame) -> None:
        self._frames.append(frame)  # the oldest frame drops out

    def find(self, capture_time_ms: float) -> SavedFrame | None:
        key = int(capture_time_ms)
        return next((f for f in self._frames if int(f.capture_time_ms) == key), None)

    def __len__(self) -> int:
        return len(self._frames)


def host_time_ms() -> float:
    return time.time() * 1000.0


class VisionModule:
    def __init__(
        self,
        detector: Detector,
        link: RegisterLink,
        config: FilterConfig | None = None,
        clock: Callable[[], float] = host_time_ms,
        save_dir: str | Path | None = None,
        buffer_size: int = 20,
    ) -> None:
        self.detector = detector
        self.link = link
        self.config = config or FilterConfig()
        self.clock = clock
        self.save_dir = Path(save_dir) if save_dir else None
        self.buffer = FrameBuffer(buffer_size)
        self.saved: list[float] = []  # capture times of frames saved after an ack

    def process(self, color: np.ndarray, depth_mm: np.ndarray | None,
                capture_time_ms: float) -> list[Detection]:
        candidates = self.detector.detect(color)
        dets = filter_detections(candidates, self.config, depth_mm)
        process_time_ms = self.clock()
        message = ml.VisionMessage(
            capture_time_ms=capture_time_ms,
            process_time_ms=process_time_ms,
            objects=[
                ml.ObjectRecord(d.cx, d.cy, int(d.depth_mm), d.class_id,
                                int(round(d.confidence * 100)))
                for d in dets
            ],
        )
        for address, values in ml.encode(message):
            self.link.write(address, values)
        self.buffer.add(SavedFrame(capture_time_ms, color, dets))
        return dets

    def poll_motion(self) -> SavedFrame | None:
        """Apply confidence overrides; if the motion side acknowledged a pick,
        clear the ack and return (and optionally save) that frame."""
        overrides = self.link.read(ml.REG_CLASS_CONF, ml.NUM_CLASS_CONF)
        for class_id, pct in enumerate(overrides):
            if pct and class_id < len(self.config.class_thresholds):
                self.config.class_thresholds[class_id] = pct / 100.0

        ack = self.link.read(ml.REG_ACK_TIME, 4)
        if not any(ack):
            return None
        self.link.write(ml.REG_ACK_TIME, [0, 0, 0, 0])
        frame = self.buffer.find(ml.words_to_double(ack))
        if frame is not None:
            self.saved.append(frame.capture_time_ms)
            if self.save_dir is not None:
                save_frame(frame, self.save_dir)
        return frame


def save_frame(frame: SavedFrame, root: Path) -> Path:
    """Write the annotated frame and one crop per detection."""
    import cv2  # only needed when saving

    from .overlay import draw_detections

    folder = root / str(int(frame.capture_time_ms))
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "frame.png"), draw_detections(frame.color, frame.detections))
    h, w = frame.color.shape[:2]
    for i, d in enumerate(frame.detections):
        x0, y0 = max(d.left, 0), max(d.top, 0)
        crop = frame.color[y0:min(d.top + d.h, h), x0:min(d.left + d.w, w)]
        if crop.size:
            name = f"{i}_class{d.class_id}_conf{int(d.confidence * 100)}.jpg"
            cv2.imwrite(str(folder / name), crop)
    return folder
