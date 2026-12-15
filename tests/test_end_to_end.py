"""The whole line in simulated time: synthetic camera -> vision -> registers
-> motion side. Deterministic, and runs in a couple of seconds."""

import math

from waste_sorter.conveyor import BeltCalibration, ConveyorTracker, PickPlanner, RobotModel
from waste_sorter.detections import FilterConfig
from waste_sorter.links import InMemoryRegisters
from waste_sorter.receiver import SimulatedMotionSide
from waste_sorter.sim import SimulatedDetector, SyntheticCamera, SyntheticConveyor
from waste_sorter.vision import VisionModule


def test_simulated_line_picks_each_item_once_and_where_it_really_is():
    now = [0.0]
    clock = lambda: now[0]  # noqa: E731
    speed = 250.0
    cal = BeltCalibration(mm_per_px=1.0, origin_px=(0, 0), camera_to_belt_mm=950)
    conveyor = SyntheticConveyor(cal, speed, items_per_s=1.0, start_ms=-2000, seed=3)
    camera = SyntheticCamera(conveyor, clock)
    registers = InMemoryRegisters()
    vision = VisionModule(SimulatedDetector(camera, seed=4), registers, FilterConfig(), clock=clock)
    motion = SimulatedMotionSide(registers, cal, ConveyorTracker(speed),
                                 PickPlanner(RobotModel(), speed), clock=clock)

    for step in range(0, 30_000, 5):  # 30 s: vision at 20 fps, motion every 5 ms
        now[0] = float(step)
        if step % 50 == 0:
            vision.process(*camera.read())
            vision.poll_motion()
        motion.poll()

    assert motion.sync.offset_ms == -camera.offset_ms
    assert len(motion.picks) >= 15

    picked, errors = [], []
    for plan in motion.picks:
        item = min(conveyor.items, key=lambda it: math.dist(
            (plan.x_mm, plan.y_mm), conveyor.position(it, plan.t_pick_ms)))
        picked.append(item.item_id)
        errors.append(math.dist((plan.x_mm, plan.y_mm), conveyor.position(item, plan.t_pick_ms)))
    assert len(set(picked)) == len(picked), "an item was picked twice"
    assert sum(errors) / len(errors) < 10.0  # mm
    assert len(vision.saved) == len(motion.picks)  # every acked frame was still buffered
