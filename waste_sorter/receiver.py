"""A simulated motion side that reads the vision messages.

It stands in for the motion controller, which is not part of this
repository: it decodes each new frame from the registers, maps detections to
belt coordinates on the host clock, tracks the items, and plans picks with
the timing model in ``conveyor.py``. It does not move a robot.
"""

from __future__ import annotations

from typing import Callable

from . import modbus_layout as ml
from .conveyor import BeltCalibration, BeltDetection, ClockSync, ConveyorTracker, PickPlan, PickPlanner
from .links import RegisterLink
from .vision import host_time_ms


class SimulatedMotionSide:
    def __init__(
        self,
        link: RegisterLink,
        calibration: BeltCalibration,
        tracker: ConveyorTracker,
        planner: PickPlanner,
        clock: Callable[[], float] = host_time_ms,
        clock_sync: ClockSync | None = None,
    ) -> None:
        self.link = link
        self.calibration = calibration
        self.tracker = tracker
        self.planner = planner
        self.clock = clock
        self.sync = clock_sync or ClockSync()
        self.last_capture_ms: float | None = None
        self.robot_free_ms = 0.0
        self.frames_received = 0
        self.picks: list[PickPlan] = []

    def set_class_confidence(self, class_id: int, percent: int) -> None:
        """Ask vision to change one class's confidence threshold."""
        self.link.write(ml.REG_CLASS_CONF + class_id, [percent])

    def poll(self) -> PickPlan | None:
        msg = ml.decode(self.link.read(0, ml.BANK_SIZE))
        if msg is not None and msg.capture_time_ms != self.last_capture_ms:
            self.last_capture_ms = msg.capture_time_ms
            self.frames_received += 1
            self.sync.update(msg.capture_time_ms, msg.process_time_ms)
            dets = []
            for o in msg.objects:
                x_mm, y_mm = self.calibration.to_belt(o.x_px, o.y_px)
                dets.append(BeltDetection(x_mm, y_mm, self.calibration.item_height(o.depth_mm),
                                          o.class_id, o.confidence_pct / 100.0))
            self.tracker.update(dets, self.sync.to_host(msg.capture_time_ms), msg.capture_time_ms)

        now = self.clock()
        if now < self.robot_free_ms:
            return None
        plan = self.planner.next_pick(self.tracker, now)
        if plan is not None:
            self.picks.append(plan)
            self.robot_free_ms = plan.busy_until_ms
            # Ack as soon as the pick is planned, while vision still has the
            # frame in its buffer; vision then saves it for review.
            self.link.write(ml.REG_ACK_TIME, list(ml.double_to_words(plan.frame_capture_ms)))
        return plan
