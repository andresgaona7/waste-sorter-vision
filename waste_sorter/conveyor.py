"""Conveyor tracking and pick feasibility (the motion side's picking logic).

Re-created for this repository: the deployed picking logic ran on the
motion controller and is not included here. This version follows the same
idea: keep a list of items, move each one along with the belt, and plan a
pick only if the robot can still reach the item inside its work window.

Units: millimetres and milliseconds. The belt runs along +y.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class BeltCalibration:
    """Pixel -> belt coordinates for a camera looking straight down."""

    mm_per_px: float = 1.0
    origin_px: tuple[float, float] = (0.0, 0.0)  # pixel at belt (0, 0)
    camera_to_belt_mm: float = 950.0

    def to_belt(self, x_px: float, y_px: float) -> tuple[float, float]:
        return ((x_px - self.origin_px[0]) * self.mm_per_px,
                (y_px - self.origin_px[1]) * self.mm_per_px)

    def item_height(self, depth_mm: float) -> float:
        return max(0.0, self.camera_to_belt_mm - depth_mm) if depth_mm > 0 else 0.0


class ClockSync:
    """Map camera-clock timestamps onto the host clock.

    Each message carries the capture time (camera clock) and the time vision
    finished (host clock). Their difference is the clock offset plus the
    processing latency, so the smallest difference seen recently is the best
    estimate of the offset; ``min_latency_ms`` removes the part of it that is
    the fastest possible processing time, if it has been measured."""

    def __init__(self, window: int = 200, min_latency_ms: float = 0.0) -> None:
        self._diffs: deque[float] = deque(maxlen=window)
        self.min_latency_ms = min_latency_ms

    def update(self, capture_ms: float, process_ms: float) -> None:
        self._diffs.append(process_ms - capture_ms)

    @property
    def offset_ms(self) -> float:
        if not self._diffs:
            raise RuntimeError("no samples yet")
        return min(self._diffs) - self.min_latency_ms

    def to_host(self, capture_ms: float) -> float:
        return capture_ms + self.offset_ms


@dataclass
class Track:
    track_id: int
    class_id: int
    confidence: float
    x_mm: float
    y_mm: float  # position at t_ref_ms
    height_mm: float
    t_ref_ms: float  # host clock
    frame_capture_ms: float  # camera clock, sent back in the pick ack
    hits: int = 1
    # open: can be planned; planned: the robot has it; skipped: unreachable.
    # Planned and skipped tracks stay until they leave the window, so later
    # frames of the same item update them instead of starting a new track.
    status: str = "open"

    def y_at(self, t_ms: float, belt_speed_mm_s: float) -> float:
        return self.y_mm + belt_speed_mm_s * (t_ms - self.t_ref_ms) / 1000.0


@dataclass(frozen=True)
class BeltDetection:
    x_mm: float
    y_mm: float
    height_mm: float
    class_id: int
    confidence: float


class ConveyorTracker:
    """Associates detections from successive frames with the same item.

    The camera sees each item in several frames. A detection that lands
    within ``gate_mm`` of a track's predicted position, with the same class,
    updates that track; otherwise it starts a new one. The gate must be wider
    than the detector's position error (a box covering half an item is off
    by a quarter of its length) and narrower than the gap between items.

    Each update blends the new detection with the predicted position
    (``smoothing`` = weight of the new detection), which averages out
    box-to-box noise."""

    def __init__(self, belt_speed_mm_s: float, gate_mm: float = 60.0,
                 smoothing: float = 0.5) -> None:
        self.belt_speed = belt_speed_mm_s
        self.gate_mm = gate_mm
        self.smoothing = smoothing
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, dets: Iterable[BeltDetection], t_capture_ms: float,
               frame_capture_ms: float) -> list[int]:
        used: set[int] = set()
        touched = []
        for d in sorted(dets, key=lambda d: d.confidence, reverse=True):
            best, best_dist = None, self.gate_mm
            for t in self.tracks.values():
                if t.track_id in used or t.class_id != d.class_id:
                    continue
                dist = math.hypot(t.x_mm - d.x_mm, t.y_at(t_capture_ms, self.belt_speed) - d.y_mm)
                if dist <= best_dist:
                    best, best_dist = t, dist
            if best is None:
                best = Track(self._next_id, d.class_id, d.confidence, d.x_mm, d.y_mm,
                             d.height_mm, t_capture_ms, frame_capture_ms)
                self.tracks[best.track_id] = best
                self._next_id += 1
            else:
                a = self.smoothing
                y_pred = best.y_at(t_capture_ms, self.belt_speed)
                best.x_mm += a * (d.x_mm - best.x_mm)
                best.y_mm = y_pred + a * (d.y_mm - y_pred)
                best.t_ref_ms = t_capture_ms
                best.height_mm, best.frame_capture_ms = d.height_mm, frame_capture_ms
                best.confidence = max(best.confidence, d.confidence)
                best.hits += 1
            used.add(best.track_id)
            touched.append(best.track_id)
        return touched

    def prune(self, now_ms: float, beyond_y_mm: float) -> None:
        """Forget items that have travelled past ``beyond_y_mm``."""
        gone = [i for i, t in self.tracks.items()
                if t.y_at(now_ms, self.belt_speed) > beyond_y_mm]
        for i in gone:
            del self.tracks[i]

    def open_tracks(self) -> list[Track]:
        return [t for t in self.tracks.values() if t.status == "open"]


@dataclass(frozen=True)
class RobotModel:
    """A simple timing model of a delta robot picking from the belt."""

    window_y_mm: tuple[float, float] = (550.0, 800.0)  # reachable stretch of belt
    window_x_mm: tuple[float, float] = (100.0, 500.0)
    home_mm: tuple[float, float] = (300.0, 650.0)
    speed_mm_s: float = 2000.0
    pick_s: float = 0.25  # descend, grip with suction, lift (tracking the belt)
    drop_s: float = 0.45  # move to the bin, release, return home

    def travel_ms(self, x_mm: float, y_mm: float) -> float:
        return 1000.0 * math.hypot(x_mm - self.home_mm[0], y_mm - self.home_mm[1]) / self.speed_mm_s


@dataclass(frozen=True)
class PickPlan:
    track_id: int
    t_pick_ms: float  # robot reaches the item
    x_mm: float
    y_mm: float  # item position at t_pick_ms
    height_mm: float
    frame_capture_ms: float
    busy_until_ms: float


@dataclass
class PickPlanner:
    robot: RobotModel
    belt_speed_mm_s: float
    target_classes: set[int] | None = None  # None = pick every class
    skipped: list[int] = field(default_factory=list)

    def plan(self, track: Track, ready_ms: float) -> PickPlan | None:
        """Earliest pick of ``track`` for a robot that leaves home at
        ``ready_ms``, or None if the item cannot be reached in the window."""
        r, v = self.robot, self.belt_speed_mm_s
        if not r.window_x_mm[0] <= track.x_mm <= r.window_x_mm[1]:
            return None
        y_enter, y_exit = r.window_y_mm
        t_enter = track.t_ref_ms + 1000.0 * (y_enter - track.y_mm) / v

        if ready_ms + r.travel_ms(track.x_mm, y_enter) <= t_enter:
            t_pick = t_enter  # wait above the window entry for the item
        else:  # chase: solve t = ready + travel(item position at t)
            t_pick = ready_ms
            for _ in range(20):
                t_new = ready_ms + r.travel_ms(track.x_mm, track.y_at(t_pick, v))
                if abs(t_new - t_pick) < 0.1:
                    break
                t_pick = t_new
            t_pick = max(t_pick, t_enter)

        y_pick = track.y_at(t_pick, v)
        y_end_of_pick = track.y_at(t_pick + 1000.0 * r.pick_s, v)
        if y_end_of_pick > y_exit:
            return None
        return PickPlan(track.track_id, t_pick, track.x_mm, y_pick, track.height_mm,
                        track.frame_capture_ms,
                        busy_until_ms=t_pick + 1000.0 * (r.pick_s + r.drop_s))

    def deadline_ms(self, track: Track) -> float:
        """When the item leaves the window."""
        return track.t_ref_ms + 1000.0 * (self.robot.window_y_mm[1] - track.y_mm) / self.belt_speed_mm_s

    def next_pick(self, tracker: ConveyorTracker, ready_ms: float) -> PickPlan | None:
        """Choose the reachable item that leaves the window first. Items that
        can no longer be reached are marked skipped instead of being chased."""
        best = None
        for track in sorted(tracker.open_tracks(), key=self.deadline_ms):
            if self.target_classes is not None and track.class_id not in self.target_classes:
                continue
            plan = self.plan(track, ready_ms)
            if plan is None:
                track.status = "skipped"
                self.skipped.append(track.track_id)
            elif best is None:
                best = plan
        if best is not None:
            tracker.tracks[best.track_id].status = "planned"
        tracker.prune(ready_ms, self.robot.window_y_mm[1])
        return best
