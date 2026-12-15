"""Register layout of the vision -> motion Modbus TCP link.

The motion side is the Modbus server; the vision PC is the client. All
registers are 16-bit holding registers.

=========  =========  ======================================================
Register   Written by Meaning
=========  =========  ======================================================
0          vision     command, 1 = data present
1          vision     status, 1 = vision running
2          vision     number of objects in this frame (0..10)
3..6       vision     capture time, ms, camera clock (float64 in 4 words)
7..10      vision     processing-finished time, ms, vision PC clock (float64)
11..14     motion     ack: capture time of the frame the robot just picked
                      from (float64). Vision saves that frame, then clears it.
15..21     motion     per-class confidence override, percent; 0 = no change
22..28     -          spare
29         vision     frame tag: XOR of registers 3..6, written with the objects
30..       vision     objects, 5 registers each: x px, y px, depth mm,
                      class id, confidence percent
=========  =========  ======================================================

A float64 timestamp is split into four 16-bit words, least significant word
first (the byte order of a little-endian PC).

The vision side writes the object block (29..) first and the header (0..10)
second, so it never overwrites the registers the motion side owns. The
reader treats a frame as complete only when register 29 matches the XOR of
registers 3..6, the capture time in the header.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Sequence

REG_CMD = 0
REG_STATUS = 1
REG_COUNT = 2
REG_CAPTURE_TIME = 3
REG_PROCESS_TIME = 7
REG_ACK_TIME = 11
REG_CLASS_CONF = 15
NUM_CLASS_CONF = 7
REG_FRAME_TAG = 29
REG_OBJECTS = 30
OBJECT_STRIDE = 5
MAX_OBJECTS = 10
BANK_SIZE = REG_OBJECTS + OBJECT_STRIDE * MAX_OBJECTS  # 80 registers


def double_to_words(value: float) -> tuple[int, int, int, int]:
    return struct.unpack("<4H", struct.pack("<d", float(value)))


def words_to_double(words: Sequence[int]) -> float:
    return struct.unpack("<d", struct.pack("<4H", *(int(w) for w in words[:4])))[0]


def frame_tag(capture_words: Sequence[int]) -> int:
    """16-bit tag of a frame: XOR of the four words of its capture time."""
    w = capture_words
    return int(w[0]) ^ int(w[1]) ^ int(w[2]) ^ int(w[3])


def _u16(v: float) -> int:
    return max(0, min(0xFFFF, int(round(v))))


@dataclass(frozen=True)
class ObjectRecord:
    x_px: int
    y_px: int
    depth_mm: int
    class_id: int
    confidence_pct: int

    def to_words(self) -> list[int]:
        return [_u16(self.x_px), _u16(self.y_px), _u16(self.depth_mm),
                _u16(self.class_id), _u16(self.confidence_pct)]


@dataclass
class VisionMessage:
    capture_time_ms: float
    process_time_ms: float
    objects: list[ObjectRecord] = field(default_factory=list)


def encode(msg: VisionMessage) -> list[tuple[int, list[int]]]:
    """Return the register writes for one frame, in the order to send them."""
    if len(msg.objects) > MAX_OBJECTS:
        raise ValueError(f"at most {MAX_OBJECTS} objects per message")
    capture = list(double_to_words(msg.capture_time_ms))
    objects_block = [frame_tag(capture)]  # register 29
    for obj in msg.objects:
        objects_block += obj.to_words()
    header = [1, 1, len(msg.objects)] + capture + list(double_to_words(msg.process_time_ms))
    return [(REG_FRAME_TAG, objects_block), (REG_CMD, header)]


def decode(bank: Sequence[int]) -> VisionMessage | None:
    """Decode a full register bank (registers 0..BANK_SIZE-1).

    Returns None when no frame has been written yet, or while the object
    block and the header belong to different frames."""
    if len(bank) < BANK_SIZE:
        raise ValueError(f"need {BANK_SIZE} registers, got {len(bank)}")
    capture = bank[REG_CAPTURE_TIME: REG_CAPTURE_TIME + 4]
    if bank[REG_CMD] != 1 or bank[REG_FRAME_TAG] != frame_tag(capture):
        return None
    count = min(bank[REG_COUNT], MAX_OBJECTS)
    objects = []
    for i in range(count):
        base = REG_OBJECTS + i * OBJECT_STRIDE
        objects.append(ObjectRecord(*bank[base: base + OBJECT_STRIDE]))
    return VisionMessage(
        capture_time_ms=words_to_double(capture),
        process_time_ms=words_to_double(bank[REG_PROCESS_TIME: REG_PROCESS_TIME + 4]),
        objects=objects,
    )
