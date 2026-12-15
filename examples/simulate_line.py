"""Run the whole pipeline on a synthetic conveyor, in real time.

Vision and motion run in separate threads, as on the real machine, and talk
only through the Modbus registers (here an in-memory register bank):

    camera -> detector -> filters -> depth -> Modbus registers -> motion side
                                                      ^               |
                                                      +---- pick ack -+

Needs only numpy:  python examples/simulate_line.py --seconds 15
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waste_sorter.conveyor import BeltCalibration, ClockSync, ConveyorTracker, PickPlanner, RobotModel
from waste_sorter.detections import FilterConfig
from waste_sorter.links import InMemoryRegisters
from waste_sorter.receiver import SimulatedMotionSide
from waste_sorter.sim import SimulatedDetector, SyntheticCamera, SyntheticConveyor
from waste_sorter.vision import VisionModule, host_time_ms


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--belt-speed", type=float, default=250.0, help="mm/s")
    p.add_argument("--items-per-s", type=float, default=1.2)
    p.add_argument("--fps", type=float, default=20.0, help="camera frame rate")
    p.add_argument("--save-dir", type=Path, help="save acknowledged frames here (needs OpenCV)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    clock = host_time_ms
    cal = BeltCalibration(mm_per_px=1.0, origin_px=(0.0, 0.0), camera_to_belt_mm=950.0)
    conveyor = SyntheticConveyor(cal, args.belt_speed, items_per_s=args.items_per_s,
                                 start_ms=clock() - 2000.0, seed=args.seed)
    camera = SyntheticCamera(conveyor, clock)
    registers = InMemoryRegisters()

    vision = VisionModule(SimulatedDetector(camera, seed=args.seed + 1), registers,
                          FilterConfig(), clock=clock, save_dir=args.save_dir)
    robot = RobotModel()
    motion = SimulatedMotionSide(registers, cal, ConveyorTracker(args.belt_speed),
                                 PickPlanner(robot, args.belt_speed), clock=clock,
                                 clock_sync=ClockSync())

    stop = threading.Event()
    stats = {"frames": 0, "sent": 0}
    latency_rng = random.Random(args.seed)

    def vision_loop() -> None:
        period = 1.0 / args.fps
        while not stop.is_set():
            start = time.perf_counter()
            color, depth, capture_ms = camera.read()
            time.sleep(latency_rng.uniform(0.010, 0.030))  # stands in for network inference
            dets = vision.process(color, depth, capture_ms)
            stats["frames"] += 1
            stats["sent"] += len(dets)
            vision.poll_motion()
            time.sleep(max(0.0, period - (time.perf_counter() - start)))

    def motion_loop() -> None:
        while not stop.is_set():
            motion.poll()
            time.sleep(0.002)

    threads = [threading.Thread(target=vision_loop), threading.Thread(target=motion_loop)]
    t_start = clock()
    print(f"Running for {args.seconds:.0f} s ...")
    for t in threads:
        t.start()
    time.sleep(args.seconds)
    stop.set()
    for t in threads:
        t.join()
    elapsed_s = (clock() - t_start) / 1000.0

    # Score each planned pick against where the item really is at pick time.
    errors, picked_items = [], []
    for plan in motion.picks:
        best = min(conveyor.items, key=lambda it: math.dist(
            (plan.x_mm, plan.y_mm), conveyor.position(it, plan.t_pick_ms)))
        errors.append(math.dist((plan.x_mm, plan.y_mm), conveyor.position(best, plan.t_pick_ms)))
        picked_items.append(best.item_id)
    t_end = clock()
    passed = [it for it in conveyor.items
              if conveyor.position(it, t_end)[1] > robot.window_y_mm[1] and it.t_spawn_ms >= t_start - 2000]

    true_offset = -camera.offset_ms
    print(f"Vision frames:        {stats['frames']} ({stats['frames'] / elapsed_s:.1f} fps)")
    print(f"Clock offset error:   {motion.sync.offset_ms - true_offset:.1f} ms "
          "(the fastest processing time, as expected)")
    print(f"Frames read by motion:{motion.frames_received:>5}")
    print(f"Picks planned:        {len(motion.picks)} ({60 * len(motion.picks) / elapsed_s:.0f} a minute)")
    print(f"Items skipped:        {len(motion.planner.skipped)} (out of reach in time)")
    print(f"Items through window: {len(passed)}")
    print(f"Duplicate picks:      {len(picked_items) - len(set(picked_items))}")
    if errors:
        print(f"Pick position error:  mean {sum(errors) / len(errors):.1f} mm, max {max(errors):.1f} mm")
    print(f"Frames saved on ack:  {len(vision.saved)}")


if __name__ == "__main__":
    main()
