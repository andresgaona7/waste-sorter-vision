"""Live detection with a RealSense camera and a YOLO model.

    python examples/run_camera.py --cfg yolov4-tiny.cfg --weights yolov4-tiny.weights \
        --names coco.names --classes 0,39,41

Without ``--modbus-host`` the messages go to an in-memory register bank, so
no motion controller is needed. With it, the vision side writes to a real
Modbus TCP server (the motion controller).

Needs: opencv-python (with CUDA for GPU speed), pyrealsense2, and pymodbus
when using --modbus-host. Press Esc to quit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from waste_sorter.camera import RealSenseCamera
from waste_sorter.detections import FilterConfig, Workspace
from waste_sorter.links import InMemoryRegisters, ModbusTcpLink
from waste_sorter.overlay import depth_colormap, draw_detections
from waste_sorter.vision import VisionModule
from waste_sorter.yolo import YoloDetector, load_class_names


class ClassMap:
    """Map the model's class ids onto the 0..N-1 ids sent to the robot, and
    drop every other class. Lets a general model (e.g. COCO) stand in for a
    custom one: --classes 39,41 sends bottles as class 0 and cups as class 1."""

    def __init__(self, detector, model_ids: list[int]) -> None:
        self.detector, self.lookup = detector, {m: i for i, m in enumerate(model_ids)}

    def detect(self, image):
        from dataclasses import replace
        return [replace(d, class_id=self.lookup[d.class_id])
                for d in self.detector.detect(image) if d.class_id in self.lookup]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cfg", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--names", help="class names file, one per line")
    p.add_argument("--classes", help="comma-separated model class ids to keep (default: all)")
    p.add_argument("--threshold", type=float, default=0.5, help="per-class confidence threshold")
    p.add_argument("--nms", type=float, default=0.2)
    p.add_argument("--workspace", default="125,500,0,480", help="x_min,x_max,y_min,y_max in pixels")
    p.add_argument("--max-depth", type=float, default=900.0, help="mm; set just above the belt")
    p.add_argument("--modbus-host")
    p.add_argument("--modbus-port", type=int, default=502)
    p.add_argument("--save-dir", type=Path)
    args = p.parse_args()

    detector = YoloDetector(args.cfg, args.weights)
    print("YOLO on", "GPU (CUDA)" if detector.cuda else "CPU")
    names = load_class_names(args.names) if args.names else None
    if args.classes:
        model_ids = [int(c) for c in args.classes.split(",")]
        detector = ClassMap(detector, model_ids)
        n_classes = len(model_ids)
        if names:
            names = [names[i] for i in model_ids]
    else:
        n_classes = len(names) if names else 80

    link = ModbusTcpLink(args.modbus_host, args.modbus_port) if args.modbus_host else InMemoryRegisters()
    config = FilterConfig(nms_iou=args.nms, workspace=Workspace(*map(int, args.workspace.split(","))),
                          class_thresholds=[args.threshold] * n_classes)
    vision = VisionModule(detector, link, config, save_dir=args.save_dir)
    camera = RealSenseCamera(max_depth_mm=args.max_depth)

    frames, t0, fps = 0, time.time(), 0.0
    try:
        while True:
            frame = camera.read()
            if frame is None:
                continue
            color, depth, capture_ms = frame
            dets = vision.process(color, depth, capture_ms)
            vision.poll_motion()
            frames += 1
            if frames % 30 == 0:
                fps, t0 = 30 / (time.time() - t0), time.time()
            view = np.hstack((draw_detections(color, dets, config.workspace), depth_colormap(depth)))
            label = ", ".join(names[d.class_id] if names else str(d.class_id) for d in dets)
            cv2.putText(view, f"{fps:.1f} fps  {len(dets)} items  {label}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("waste-sorter-vision", view)
            if cv2.waitKey(1) == 27:
                break
    finally:
        camera.close()
        if hasattr(link, "close"):
            link.close()


if __name__ == "__main__":
    main()
