import pytest

from waste_sorter import modbus_layout as ml
from waste_sorter.links import InMemoryRegisters


def write_all(link, msg):
    for address, values in ml.encode(msg):
        link.write(address, values)


def test_double_split_into_four_words_least_significant_first():
    assert ml.double_to_words(1.0) == (0, 0, 0, 0x3FF0)
    t = 1_633_046_400_123.0
    assert ml.words_to_double(ml.double_to_words(t)) == t


def test_encode_writes_object_block_first_then_header():
    msg = ml.VisionMessage(1000.0, 1040.0, [ml.ObjectRecord(320, 240, 870, 2, 93)])
    writes = ml.encode(msg)
    assert [a for a, _ in writes] == [ml.REG_FRAME_TAG, ml.REG_CMD]
    objects_block, header = writes[0][1], writes[1][1]
    assert len(header) == 11 and header[:3] == [1, 1, 1]
    assert objects_block[0] == ml.frame_tag(header[3:7])
    assert objects_block[1:] == [320, 240, 870, 2, 93]


def test_round_trip_through_registers():
    link = InMemoryRegisters()
    objs = [ml.ObjectRecord(100 + i, 200 + i, 850, i, 90) for i in range(3)]
    write_all(link, ml.VisionMessage(5_000.5, 5_031.25, objs))
    got = ml.decode(link.read(0, ml.BANK_SIZE))
    assert got.capture_time_ms == 5_000.5
    assert got.process_time_ms == 5_031.25
    assert got.objects == objs


def test_vision_never_overwrites_registers_the_motion_side_owns():
    link = InMemoryRegisters()
    motion_owned = list(range(1, 12))  # ack (11..14) and class confidence (15..21)
    link.write(ml.REG_ACK_TIME, motion_owned)
    write_all(link, ml.VisionMessage(1.0, 2.0, [ml.ObjectRecord(1, 2, 3, 4, 5)] * 10))
    assert link.read(ml.REG_ACK_TIME, 11) == motion_owned


def test_decode_rejects_a_half_written_frame():
    link = InMemoryRegisters()
    assert ml.decode(link.read(0, ml.BANK_SIZE)) is None  # nothing written yet
    write_all(link, ml.VisionMessage(1000.0, 1010.0, [ml.ObjectRecord(1, 1, 1, 1, 1)]))
    # The next frame's object block has landed, its header has not.
    link.write(*ml.encode(ml.VisionMessage(2000.0, 2010.0, []))[0])
    assert ml.decode(link.read(0, ml.BANK_SIZE)) is None


def test_values_are_clamped_to_16_bits_and_object_count_is_limited():
    assert ml.ObjectRecord(-5, 70_000, 870, 1, 99).to_words()[:2] == [0, 0xFFFF]
    with pytest.raises(ValueError):
        ml.encode(ml.VisionMessage(0.0, 0.0, [ml.ObjectRecord(0, 0, 0, 0, 0)] * 11))
