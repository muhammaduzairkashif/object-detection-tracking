"""
main.py
-------
Real-time object detection + tracking pipeline.

Usage:
    python main.py --source 0
    python main.py --source data/sample.mp4 --tracker deepsort --save

Run `python main.py --help` for all options.
"""

import argparse
import os
import sys

import cv2

from src.detector import ObjectDetector
from src.sort_tracker import Sort
from src.utils import FPSCounter, draw_fps, draw_track, make_video_writer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time object detection and tracking")
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g. 0) or path to a video file (default: 0)",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics YOLO weights")
    parser.add_argument(
        "--tracker", choices=["sort", "deepsort"], default="sort", help="Tracking algorithm"
    )
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    parser.add_argument(
        "--classes",
        default=None,
        help="Comma-separated COCO class IDs to keep, e.g. '0,2,3'. Default: all classes",
    )
    parser.add_argument("--img-size", type=int, default=640, help="YOLO inference resolution")
    parser.add_argument("--save", action="store_true", help="Save annotated output video")
    parser.add_argument(
        "--output", default="output/result.mp4", help="Output video path (used with --save)"
    )
    parser.add_argument(
        "--no-display", action="store_true", help="Disable the live preview window"
    )
    parser.add_argument(
        "--max-age", type=int, default=20, help="Frames to keep a track alive without a match"
    )
    parser.add_argument(
        "--min-hits", type=int, default=3, help="Consecutive hits required to confirm a track"
    )
    return parser.parse_args()


def resolve_source(source: str):
    """Return int(webcam index) if `source` looks like an int, else the path string."""
    try:
        return int(source)
    except ValueError:
        return source


def main() -> int:
    args = parse_args()

    classes = None
    if args.classes:
        classes = [int(c) for c in args.classes.split(",")]

    print(f"[INFO] Loading detector: {args.model}")
    detector = ObjectDetector(
        model_path=args.model,
        conf_threshold=args.conf,
        img_size=args.img_size,
        classes=classes,
    )

    print(f"[INFO] Initializing tracker: {args.tracker}")
    use_deepsort = args.tracker == "deepsort"
    if use_deepsort:
        from src.deepsort_tracker import DeepSortTracker

        tracker = DeepSortTracker(max_age=args.max_age, n_init=args.min_hits)
    else:
        tracker = Sort(max_age=args.max_age, min_hits=args.min_hits, iou_threshold=0.3)

    source = resolve_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {args.source}")
        return 1

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.save:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        writer = make_video_writer(args.output, src_fps, (frame_w, frame_h))
        print(f"[INFO] Saving annotated output to: {args.output}")

    fps_counter = FPSCounter()

    print("[INFO] Starting stream. Press 'q' in the preview window to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[INFO] End of stream / cannot read frame.")
                break

            detections = detector.detect(frame)

            if use_deepsort:
                tracks = tracker.update(detections, frame)
            else:
                tracks = tracker.update(detections)

            for x1, y1, x2, y2, track_id, conf, cls_id in tracks:
                label = detector.get_class_name(cls_id)
                draw_track(frame, (x1, y1, x2, y2), int(track_id), label, float(conf))

            fps = fps_counter.tick()
            draw_fps(frame, fps)

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Object Detection and Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] Quit requested by user.")
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
