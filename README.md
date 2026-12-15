# waste-sorter-vision

The vision side of a robot that sorts plastic waste on a moving conveyor.
A camera above the belt finds and classifies each item with YOLO, measures
how far away it is with a depth camera, timestamps it, and sends it to the
robot's motion controller over Modbus TCP. A delta robot then picks the
item off the belt with suction.

The system was deployed in a recycling plant. This repository holds a
cleaned-up version of the vision code I wrote for it, plus a simulator so
it runs without the camera, the trained model or the robot.

Project write-up: **[A Robot That Sorts Plastic Waste on a Moving Conveyor](TODO-WEBSITE-URL/posts/post_06/)**
<!-- TODO: replace TODO-WEBSITE-URL once the portfolio site is live. -->

## What the code shows

| Part | File | What it does |
| --- | --- | --- |
| Detection filters | `waste_sorter/detections.py` | Confidence threshold, non-maximum suppression, workspace limits, per-class confidence, and a minimum distance between detections, so each item reaches the robot once |
| Depth | `waste_sorter/detections.py`, `camera.py` | RealSense colour and depth aligned pixel to pixel. Depth beyond the items is clipped to zero, so the mean of the non-zero pixels in a box is the item's own depth |
| GPU YOLO | `waste_sorter/yolo.py` | Any Darknet model through OpenCV's DNN module, on CUDA when available |
| Timestamps | `waste_sorter/vision.py`, `conveyor.py` | Each frame carries its capture time (camera clock) and the time processing finished (PC clock). The motion side uses both to place the item on its own clock |
| Modbus message | `waste_sorter/modbus_layout.py` | Register layout: header, timestamps as float64 split into four registers, up to 10 objects of 5 registers each, and registers the motion side writes back |
| Pick feedback | `waste_sorter/vision.py` | The motion side acknowledges a pick with the frame's capture time; vision saves that frame and crops for review, and accepts per-class confidence changes |
| Conveyor tracking and pick feasibility | `waste_sorter/conveyor.py`, `receiver.py` | Tracks items as the belt moves them, and plans a pick only if the robot can reach the item before it leaves the work window; others are skipped, not chased |

```
camera ──► YOLO ──► filters ──► depth ──► Modbus registers ──► motion side
 (colour + depth,                           ▲                (track items on the belt,
  capture time)                             │                 check the pick is still
                                            └── pick ack ─────  reachable, plan it)
```

Vision and motion run in separate threads (separate machines in
deployment) and share nothing but the registers.

## Run it

Python 3.10 or newer. The core and the simulation need only numpy:

```sh
pip install numpy pytest
python examples/simulate_line.py --seconds 15
pytest
```

The simulation runs vision at about 20 frames a second and the motion side in
its own thread, on a synthetic belt. Its detector does not run a network: it
reports the true items with typical detector errors (position noise, missed
items, duplicate boxes, an item split in two, weak false positives), which
exercises the filters, the Modbus link and the tracking. Example output:

```
Vision frames:        377 (18.8 fps)
Clock offset error:   12.4 ms (the fastest processing time, as expected)
Picks planned:        13 (39 a minute)
Duplicate picks:      0
Pick position error:  mean 9.3 mm, max 29.7 mm
```

These numbers describe the simulator, not the real machine; the post has the
measured results.

### With a camera and a model

```sh
pip install opencv-python pyrealsense2       # OpenCV built with CUDA for GPU speed
python examples/run_camera.py --cfg yolov4-tiny.cfg --weights yolov4-tiny.weights \
    --names coco.names --classes 39,41         # bottles and cups from COCO
```

No model weights ship with this repository. To try it, download the public
YOLOv4-tiny COCO files (`yolov4-tiny.cfg`, `yolov4-tiny.weights`, `coco.names`)
from the [Darknet project](https://github.com/AlexeyAB/darknet). To use your own
model, train a Darknet YOLO on your classes and pass its `.cfg`, `.weights` and
names file; leave out `--classes` to keep all of them.

Add `--modbus-host <ip>` (and `pip install pymodbus`) to write to a real Modbus
TCP server. Without it, messages go to an in-memory register bank.

## Modbus register layout

The motion controller is the Modbus server; vision is the client.

| Register | Written by | Content |
| --- | --- | --- |
| 0 | vision | command, 1 = data present |
| 1 | vision | status, 1 = running |
| 2 | vision | number of objects (0–10) |
| 3–6 | vision | capture time, ms, camera clock (float64) |
| 7–10 | vision | processing-finished time, ms, PC clock (float64) |
| 11–14 | motion | pick ack: capture time of the frame the item came from |
| 15–21 | motion | per-class confidence override, percent (0 = unchanged) |
| 22–28 | — | spare |
| 29 | vision | frame tag, XOR of registers 3–6 |
| 30– | vision | objects: x px, y px, depth mm, class id, confidence % |

Vision writes the objects and frame tag first and the header second, and never
writes registers 11–21. The reader accepts a frame only when the tag matches the
header, so it never mixes the objects of one frame with the header of another.

## What is new, removed or simulated

- **Re-created for this repository:** the conveyor tracking and pick-feasibility
  logic (`conveyor.py`, `receiver.py`). The deployed version ran on the motion
  controller and is not included; this one follows the same approach with a
  simple robot timing model and no trajectory planning. The minimum-distance
  filter and the frame tag are also new code.
- **Simulated:** the camera, the detector and the motion side (`sim.py`,
  `receiver.py`), so everything runs on a laptop.
- **Removed:** the trained model and the plant data, images and logs, which
  belong to the deployment, and the vendor-specific motion side.
- **Changed from the deployed script:** split into modules with tests;
  hard-coded paths and settings became arguments; objects start at register 30
  so they no longer share registers 20–21 with the confidence overrides;
  per-class thresholds are compared in the same units; the frame buffer drops
  the oldest frame rather than the newest; boxes that cross the image edge no
  longer read the wrong depth pixels.

## Layout

```
waste_sorter/
  detections.py    filters, NMS, depth per box
  modbus_layout.py register map, encode/decode
  links.py         register link: in-memory or Modbus TCP
  vision.py        per-frame pipeline, frame buffer, pick feedback
  conveyor.py      belt calibration, clock sync, tracking, pick feasibility
  receiver.py      simulated motion side
  sim.py           synthetic conveyor, camera and detector
  yolo.py          YOLO via OpenCV DNN (optional)
  camera.py        RealSense (optional)
  overlay.py       drawing (optional)
examples/          simulate_line.py, run_camera.py
tests/             unit tests and an end-to-end run in simulated time
```

## License

MIT. See [LICENSE](LICENSE).
