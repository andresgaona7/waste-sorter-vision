import math

import pytest

from waste_sorter.conveyor import (
    BeltCalibration, BeltDetection, ClockSync, ConveyorTracker, PickPlanner, RobotModel, Track,
)

V = 250.0  # belt speed, mm/s
ROBOT = RobotModel(window_y_mm=(550, 800), window_x_mm=(100, 500), home_mm=(300, 650),
                   speed_mm_s=2000, pick_s=0.25, drop_s=0.45)


def track(y_mm, t_ms=0.0, x_mm=300.0, tid=1):
    return Track(tid, 0, 0.9, x_mm, y_mm, 50.0, t_ms, frame_capture_ms=t_ms)


def test_calibration_maps_pixels_and_depth():
    cal = BeltCalibration(mm_per_px=0.5, origin_px=(100, 0), camera_to_belt_mm=950)
    assert cal.to_belt(300, 40) == (100.0, 20.0)
    assert cal.item_height(870) == 80.0
    assert cal.item_height(0) == 0.0  # no depth reading


def test_clock_sync_uses_the_smallest_delay():
    sync = ClockSync()
    for capture, process in [(0, 5030), (50, 5072), (100, 5121), (150, 5195)]:
        sync.update(capture, process)
    assert sync.offset_ms == 5021  # 5000 offset + 21 ms fastest processing
    sync.min_latency_ms = 21
    assert sync.to_host(1000) == 6000


def test_tracker_follows_one_item_across_frames():
    tr = ConveyorTracker(V, gate_mm=40, smoothing=0.5)
    tr.update([BeltDetection(300, 100, 50, 2, 0.9)], t_capture_ms=0, frame_capture_ms=0)
    # 200 ms later the item should be at 150 mm; the detection says 154
    tr.update([BeltDetection(302, 154, 50, 2, 0.8)], t_capture_ms=200, frame_capture_ms=200)
    assert len(tr.tracks) == 1
    t = next(iter(tr.tracks.values()))
    assert t.hits == 2 and t.frame_capture_ms == 200
    assert (t.x_mm, t.y_mm) == (301, 152)  # halfway between prediction and detection


def test_tracker_starts_new_tracks_for_other_class_or_far_detections():
    tr = ConveyorTracker(V, gate_mm=40)
    tr.update([BeltDetection(300, 100, 50, 2, 0.9)], 0, 0)
    tr.update([BeltDetection(300, 150, 50, 3, 0.9),      # other class
               BeltDetection(300, 300, 50, 2, 0.9)], 200, 200)  # too far
    assert len(tr.tracks) == 3


def test_planner_waits_at_window_entry_for_an_upstream_item():
    planner = PickPlanner(ROBOT, V)
    plan = planner.plan(track(y_mm=300), ready_ms=0)
    assert plan.t_pick_ms == pytest.approx(1000 * (550 - 300) / V)  # 1000 ms
    assert plan.y_mm == pytest.approx(550)


def test_planner_chases_an_item_already_in_the_window():
    planner = PickPlanner(ROBOT, V)
    t = track(y_mm=600)
    plan = planner.plan(t, ready_ms=0)
    # The robot arrives exactly where the item is at that moment.
    travel = ROBOT.travel_ms(plan.x_mm, t.y_at(plan.t_pick_ms, V))
    assert plan.t_pick_ms == pytest.approx(travel, abs=0.2)
    assert plan.y_mm == pytest.approx(t.y_at(plan.t_pick_ms, V))
    assert plan.busy_until_ms == pytest.approx(plan.t_pick_ms + 700)


def test_planner_rejects_items_it_cannot_reach_in_time():
    planner = PickPlanner(ROBOT, V)
    assert planner.plan(track(y_mm=760), ready_ms=0) is None  # leaves during the pick
    assert planner.plan(track(y_mm=300, x_mm=50), ready_ms=0) is None  # off to the side
    assert planner.plan(track(y_mm=300), ready_ms=2500) is None  # robot busy too long


def test_next_pick_takes_the_earliest_deadline_and_marks_the_rest():
    tr = ConveyorTracker(V)
    tr.tracks = {1: track(400, tid=1), 2: track(500, tid=2), 3: track(790, tid=3)}
    planner = PickPlanner(ROBOT, V)
    plan = planner.next_pick(tr, ready_ms=0)
    assert plan.track_id == 2  # 3 is unreachable, 2 leaves before 1
    assert tr.tracks[2].status == "planned" and tr.tracks[3].status == "skipped"
    assert planner.skipped == [3]
    # Track 2 is not planned twice; the next pick is track 1.
    assert planner.next_pick(tr, ready_ms=0).track_id == 1
    assert planner.next_pick(tr, ready_ms=0) is None


def test_a_planned_item_seen_again_is_not_picked_twice():
    tr = ConveyorTracker(V)
    tr.update([BeltDetection(300, 400, 50, 0, 0.9)], 0, 0)
    planner = PickPlanner(ROBOT, V)
    assert planner.next_pick(tr, 0) is not None
    tr.update([BeltDetection(300, 425, 50, 0, 0.9)], 100, 100)  # same item, next frame
    assert len(tr.tracks) == 1
    assert planner.next_pick(tr, 0) is None


def test_prune_forgets_items_past_the_window():
    tr = ConveyorTracker(V)
    tr.tracks = {1: track(700, tid=1), 2: track(100, tid=2)}
    tr.prune(now_ms=1000, beyond_y_mm=800)  # item 1 is now at 950 mm
    assert list(tr.tracks) == [2]


def test_target_classes_limit_what_is_picked():
    tr = ConveyorTracker(V)
    tr.tracks = {1: track(400, tid=1)}
    assert PickPlanner(ROBOT, V, target_classes={5}).next_pick(tr, 0) is None
    assert math.isclose(PickPlanner(ROBOT, V, target_classes={0}).next_pick(tr, 0).y_mm, 550)
