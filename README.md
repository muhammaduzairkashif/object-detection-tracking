# Real-Time Object Detection and Tracking

Real-time object detection and multi-object tracking pipeline built with **OpenCV**, **YOLOv8 (Ultralytics)**, and **SORT / Deep SORT**. It reads video from a webcam or a video file, detects objects frame-by-frame, tracks them across frames with a persistent ID, and displays/saves the annotated output live.

## Features

- 📹 Real-time video input from a **webcam** or a **video file** (OpenCV `VideoCapture`)
- 🎯 Object detection using a **pre-trained YOLOv8** model (swap in any Ultralytics YOLO weight, incl. custom-trained ones)
- 🧠 Multi-object tracking with a from-scratch **SORT** implementation (Kalman Filter + Hungarian Algorithm) or optional **Deep SORT** (appearance-based re-ID) for more robust tracking through occlusion
- 🟩 Bounding boxes, class labels, confidence scores, and persistent **tracking IDs** drawn on every frame
- 💾 Optional output video saving (`.mp4`/`.avi`)
- ⚙️ Configurable confidence threshold, class filtering, model choice, tracker choice, and more via CLI flags
- 📊 Live FPS counter overlay

## Demo

```
python main.py --source 0                         # webcam
python main.py --source data/sample.mp4            # video file
python main.py --source data/sample.mp4 --tracker deepsort --save
```

## Project Structure

```
object-detection-tracking/
├── main.py                # Entry point: wires up video I/O, detector, tracker, display
├── requirements.txt
├── README.md
├── LICENSE
├── src/
│   ├── __init__.py
│   ├── detector.py        # YOLOv8 wrapper (Ultralytics)
│   ├── sort_tracker.py    # SORT: Kalman Filter + Hungarian assignment (from scratch)
│   ├── deepsort_tracker.py# Thin wrapper around deep-sort-realtime (optional tracker)
│   └── utils.py           # Drawing utils, FPS counter, color map, video writer
├── data/                  # Put sample input videos here (gitignored except .gitkeep)
└── output/                # Saved annotated videos land here (gitignored except .gitkeep)
```

## Installation

```bash
git clone https://github.com/<your-username>/object-detection-tracking.git
cd object-detection-tracking

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> The first run will auto-download the YOLOv8 weights (e.g. `yolov8n.pt`, ~6 MB) from Ultralytics.

### GPU (optional but recommended)

If you have an NVIDIA GPU, install a CUDA-enabled build of PyTorch **before** `pip install -r requirements.txt` — see https://pytorch.org/get-started/locally/. The pipeline runs on CPU by default with no extra setup.

## Usage

```bash
python main.py [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index (e.g. `0`) or path to a video file |
| `--model` | `yolov8n.pt` | Ultralytics YOLO weights (`yolov8n/s/m/l/x.pt` or a custom `.pt`) |
| `--tracker` | `sort` | Tracking algorithm: `sort` or `deepsort` |
| `--conf` | `0.4` | Detection confidence threshold |
| `--classes` | `None` | Comma-separated COCO class IDs to keep, e.g. `0,2,3` (person, car, motorbike). Omit for all classes |
| `--save` | off | Save annotated output video to `output/` |
| `--output` | `output/result.mp4` | Output video path (used with `--save`) |
| `--no-display` | off | Don't open a live preview window (useful on headless servers) |
| `--img-size` | `640` | Inference resolution for YOLO |

### Examples

```bash
# Webcam, default settings
python main.py --source 0

# Video file, only track people (COCO class 0), save output
python main.py --source data/traffic.mp4 --classes 0 --save

# Higher accuracy model + Deep SORT for occlusion-heavy scenes
python main.py --source data/crowd.mp4 --model yolov8m.pt --tracker deepsort --save

# Headless run on a server, save to a custom path
python main.py --source data/input.mp4 --no-display --save --output output/annotated.mp4
```

Press **`q`** in the preview window to quit at any time.

## How It Works

1. **Video Input** (`main.py` + OpenCV `VideoCapture`) — reads frames from webcam or file.
2. **Detection** (`src/detector.py`) — each frame is passed to a YOLOv8 model, returning bounding boxes `[x1, y1, x2, y2]`, confidence scores, and class IDs.
3. **Tracking**:
   - **SORT** (`src/sort_tracker.py`): each track is a Kalman Filter that predicts the next position of an object. Detections are matched to existing tracks by **IoU** using the **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`). Unmatched detections spawn new tracks; tracks with no matching detection for `max_age` frames are deleted.
   - **Deep SORT** (`src/deepsort_tracker.py`, optional): adds a CNN appearance embedding on top of SORT's motion model, so tracks survive brief occlusions and ID switches are reduced. Uses the `deep-sort-realtime` package.
4. **Rendering** (`src/utils.py`) — draws a colored bounding box per track (color is a deterministic hash of the track ID), a label with the class name + confidence, and the persistent track ID, plus a live FPS counter.
5. **Output** — the annotated stream is shown live in an OpenCV window and optionally written to disk with `cv2.VideoWriter`.

## Requirements

- Python 3.9+
- See `requirements.txt` for exact packages: `ultralytics`, `opencv-python`, `numpy`, `scipy`, `filterpy`, `deep-sort-realtime` (optional tracker).

## Extending This Project

- Swap `yolov8n.pt` for `yolov8s/m/l/x.pt` for higher accuracy at the cost of speed, or plug in a custom-trained YOLO model (`--model path/to/best.pt`).
- Swap in Faster R-CNN (torchvision) by implementing a new detector class with the same `.detect(frame) -> [[x1,y1,x2,y2,conf,cls], ...]` interface as `ObjectDetector`.
- Add analytics (counting line crossings, zone dwell time, speed estimation) by consuming the `tracks` list returned every frame in `main.py`.

## License

MIT — see [LICENSE](LICENSE).
