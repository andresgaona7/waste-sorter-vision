"""Intel RealSense colour + aligned depth (requires ``pip install pyrealsense2``)."""

from __future__ import annotations

import numpy as np

from .detections import clip_depth


class RealSenseCamera:
    def __init__(self, width: int = 640, height: int = 480, fps: int = 30,
                 min_depth_mm: float = 100, max_depth_mm: float = 900,
                 fill_holes: bool = True) -> None:
        import pyrealsense2 as rs  # optional dependency

        self._rs = rs
        config = rs.config()
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.pipeline = rs.pipeline()
        profile = self.pipeline.start(config)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)  # depth pixels line up with colour pixels
        self.hole_filling = rs.hole_filling_filter() if fill_holes else None
        self.min_depth_mm, self.max_depth_mm = min_depth_mm, max_depth_mm

    def read(self) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Return (colour BGR, depth in mm, capture time in ms on the camera
        clock), or None if a frame was dropped."""
        frames = self.pipeline.wait_for_frames()
        capture_time_ms = frames.get_color_frame().get_timestamp()
        aligned = self.align.process(frames)
        depth_frame, color_frame = aligned.get_depth_frame(), aligned.get_color_frame()
        if not depth_frame or not color_frame:
            return None
        if self.hole_filling is not None:
            depth_frame = self.hole_filling.process(depth_frame)
        color = np.asanyarray(color_frame.get_data())
        depth_mm = np.asanyarray(depth_frame.get_data()) * self.depth_scale * 1000.0
        return color, clip_depth(depth_mm, self.min_depth_mm, self.max_depth_mm), capture_time_ms

    def close(self) -> None:
        self.pipeline.stop()
