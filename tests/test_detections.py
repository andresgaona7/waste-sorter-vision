import numpy as np
import pytest

from waste_sorter.detections import (
    Detection, FilterConfig, Workspace, box_depth, clip_depth, filter_detections,
    iou, min_distance_filter, non_max_suppression, parse_yolo_output, passes_class_threshold,
)


def det(cx, cy, w=60, h=60, c=0, conf=0.9):
    return Detection(cx, cy, w, h, c, conf)


def test_parse_yolo_output_scales_boxes_and_takes_best_class():
    rows = np.array([
        [0.5, 0.25, 0.1, 0.2, 0.99, 0.1, 0.8, 0.05],  # class 1 at 0.8
        [0.1, 0.10, 0.1, 0.1, 0.99, 0.05, 0.02, 0.04],  # below threshold
    ])
    dets = parse_yolo_output(rows, image_width=640, image_height=480, min_confidence=0.3)
    assert len(dets) == 1
    d = dets[0]
    assert (d.cx, d.cy, d.w, d.h, d.class_id) == (320, 120, 64, 96, 1)
    assert d.confidence == pytest.approx(0.8)


def test_parse_yolo_output_empty():
    assert parse_yolo_output(np.zeros((0, 8)), 640, 480, 0.3) == []


def test_iou_identical_and_disjoint():
    assert iou(det(100, 100), det(100, 100)) == pytest.approx(1.0)
    assert iou(det(100, 100), det(300, 300)) == 0.0


def test_nms_keeps_most_confident_of_overlapping_boxes():
    a, b, far = det(100, 100, conf=0.9), det(104, 98, conf=0.7), det(300, 100, conf=0.8)
    kept = non_max_suppression([b, a, far], iou_threshold=0.2)
    assert kept == [a, far]


def test_min_distance_merges_a_split_item_but_keeps_neighbours():
    # One long item seen as two halves: little overlap, so NMS keeps both.
    top, bottom = det(200, 180, h=50, conf=0.9), det(200, 220, h=50, conf=0.8)
    neighbour = det(200, 330, conf=0.85)
    assert len(non_max_suppression([top, bottom, neighbour], 0.2)) == 3
    assert min_distance_filter([top, bottom, neighbour], 50) == [top, neighbour]


def test_class_thresholds_are_per_class_and_unknown_classes_are_dropped():
    thresholds = [0.5, 0.9]
    assert passes_class_threshold(det(0, 0, c=0, conf=0.6), thresholds)
    assert not passes_class_threshold(det(0, 0, c=1, conf=0.6), thresholds)
    assert not passes_class_threshold(det(0, 0, c=2, conf=0.99), thresholds)


def test_workspace_bounds_are_exclusive():
    ws = Workspace(100, 200, 0, 480)
    assert ws.contains(det(150, 10))
    assert not ws.contains(det(100, 10))
    assert not ws.contains(det(200, 10))


def test_clip_depth_zeros_belt_and_too_close():
    depth = np.array([[50.0, 400.0, 900.0, 950.0]])
    assert clip_depth(depth, 100, 900).tolist() == [[0, 400.0, 900.0, 0]]


def test_box_depth_averages_nonzero_pixels_and_handles_image_edges():
    depth = np.zeros((100, 100))
    depth[0:10, 0:10] = 800.0
    depth[0:5, 0:5] = 0.0  # holes are ignored
    assert box_depth(depth, det(2, 2, w=20, h=20)) == pytest.approx(800.0)  # box starts off-image
    assert box_depth(depth, det(80, 80, w=10, h=10)) == 0.0


def test_filter_detections_end_to_end():
    depth = np.zeros((480, 640))
    depth[170:230, 170:230] = 870.0
    candidates = [
        det(200, 200, conf=0.95),               # the item
        det(203, 198, conf=0.80),               # duplicate box
        det(400, 300, c=3, conf=0.20),          # weak false positive
        det(50, 200, conf=0.99),                # outside the workspace
        det(300, 100, c=9, conf=0.99),          # class the robot doesn't handle
    ]
    out = filter_detections(candidates, FilterConfig(), depth)
    assert len(out) == 1
    assert (out[0].cx, out[0].cy) == (200, 200)
    assert out[0].depth_mm == pytest.approx(870.0)


def test_filter_detections_keeps_at_most_max_objects_most_confident_first():
    candidates = [det(130 + 30 * i, 100 + 60 * (i % 2), w=20, h=20, conf=0.6 + 0.02 * i)
                  for i in range(12)]
    out = filter_detections(candidates, FilterConfig(min_center_distance_px=0, max_objects=10))
    assert len(out) == 10
    assert [d.confidence for d in out] == sorted((d.confidence for d in out), reverse=True)
