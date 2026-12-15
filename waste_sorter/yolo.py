"""YOLO through OpenCV's DNN module, on the GPU when OpenCV has CUDA.

Any Darknet model works: pass its ``.cfg`` and ``.weights``. No weights ship
with this repository; see the README for how to get public ones or plug in
your own.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .detections import Detection, parse_yolo_output


class YoloDetector:
    def __init__(
        self,
        cfg_path: str | Path,
        weights_path: str | Path,
        input_size: tuple[int, int] = (416, 320),  # width, height; multiples of 32
        min_confidence: float = 0.1,
        use_cuda: bool = True,
    ) -> None:
        self.net = cv2.dnn.readNetFromDarknet(str(cfg_path), str(weights_path))
        self.cuda = use_cuda and cv2.cuda.getCudaEnabledDeviceCount() > 0
        if self.cuda:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        names = self.net.getLayerNames()
        out_ids = np.array(self.net.getUnconnectedOutLayers()).flatten()
        self.output_layers = [names[i - 1] for i in out_ids]
        self.input_size = input_size
        self.min_confidence = min_confidence

    def detect(self, color_image: np.ndarray) -> list[Detection]:
        h, w = color_image.shape[:2]
        blob = cv2.dnn.blobFromImage(color_image, 1 / 255.0, self.input_size,
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        rows = np.vstack(self.net.forward(self.output_layers))
        return parse_yolo_output(rows, w, h, self.min_confidence)


def load_class_names(path: str | Path) -> list[str]:
    return Path(path).read_text().strip().splitlines()
