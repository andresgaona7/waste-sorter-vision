"""Drawing helpers for the operator view (requires OpenCV)."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .detections import Detection, Workspace

CLASS_COLORS = [  # BGR
    (255, 153, 255), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (255, 255, 255),
]


def draw_detections(image: np.ndarray, dets: Sequence[Detection],
                    workspace: Workspace | None = None) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    if workspace is not None:
        for x in (workspace.x_min, workspace.x_max):
            cv2.line(out, (x, 0), (x, h), (255, 0, 0), 2)
        for y in (workspace.y_min, workspace.y_max):
            cv2.line(out, (0, y), (w, y), (255, 0, 0), 2)
    for d in dets:
        color = CLASS_COLORS[d.class_id % len(CLASS_COLORS)]
        cv2.rectangle(out, (d.left, d.top), (d.left + d.w, d.top + d.h), color, 2)
        cv2.circle(out, (d.cx, d.cy), 4, color, -1)
        label = f"c{d.class_id} {int(d.confidence * 100)}% z{int(d.depth_mm)}"
        cv2.putText(out, label, (d.left, max(d.top - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return out


def depth_colormap(depth_mm: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(cv2.convertScaleAbs(depth_mm, alpha=0.25), cv2.COLORMAP_OCEAN)
