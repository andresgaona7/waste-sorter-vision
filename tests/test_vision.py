import numpy as np

from waste_sorter import modbus_layout as ml
from waste_sorter.detections import Detection, FilterConfig
from waste_sorter.links import InMemoryRegisters
from waste_sorter.vision import FrameBuffer, SavedFrame, VisionModule


class FixedDetector:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, image):
        return list(self.dets)


def make_module():
    dets = [Detection(200, 150, 60, 60, 1, 0.9), Detection(202, 152, 58, 60, 1, 0.7)]
    link = InMemoryRegisters()
    clock = iter(range(10_000, 20_000, 40)).__next__
    return VisionModule(FixedDetector(dets), link, FilterConfig(), clock=clock), link


def test_frame_buffer_drops_the_oldest_frame():
    buf = FrameBuffer(size=3)
    for t in range(5):
        buf.add(SavedFrame(float(t), np.zeros((1, 1, 3)), []))
    assert len(buf) == 3
    assert buf.find(0) is None and buf.find(1) is None
    assert buf.find(4).capture_time_ms == 4


def test_process_sends_one_object_per_item_with_depth():
    vision, link = make_module()
    depth = np.full((480, 640), 880.0)
    vision.process(np.zeros((480, 640, 3), np.uint8), depth, capture_time_ms=777.0)
    msg = ml.decode(link.read(0, ml.BANK_SIZE))
    assert msg.capture_time_ms == 777.0 and msg.process_time_ms == 10_000
    assert msg.objects == [ml.ObjectRecord(200, 150, 880, 1, 90)]


def test_motion_side_can_raise_a_class_threshold():
    vision, link = make_module()
    link.write(ml.REG_CLASS_CONF + 1, [95])  # class 1 now needs 95 %
    vision.poll_motion()
    assert vision.config.class_thresholds[1] == 0.95
    vision.process(np.zeros((480, 640, 3), np.uint8), None, 1.0)
    assert ml.decode(link.read(0, ml.BANK_SIZE)).objects == []


def test_pick_ack_returns_that_frame_and_clears_the_ack():
    vision, link = make_module()
    for t in (100.0, 150.0, 200.0):
        vision.process(np.zeros((480, 640, 3), np.uint8), None, t)
    link.write(ml.REG_ACK_TIME, list(ml.double_to_words(150.0)))
    frame = vision.poll_motion()
    assert frame.capture_time_ms == 150.0 and len(frame.detections) == 1
    assert link.read(ml.REG_ACK_TIME, 4) == [0, 0, 0, 0]
    assert vision.poll_motion() is None
