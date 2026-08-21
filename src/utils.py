"""
utils.py
--------
Small helpers shared by main.py: deterministic per-ID colors, drawing
annotated boxes/labels/IDs, an FPS counter, and a VideoWriter factory.
"""

import time
from typing import Optional, Tuple

import cv2
import numpy as np


def id_to_color(track_id: int) -> Tuple[int, int, int]:
    """Deterministic, visually distinct BGR color for a given track ID."""
    np.random.seed(int(track_id) * 7 + 3)
    return tuple(int(c) for c in np.random.randint(60, 255, size=3))


def draw_track(
    frame: np.ndarray,
    box: np.ndarray,
    track_id: int,
    label: str,
    conf: float,
    color: Optional[Tuple[int, int, int]] = None,
) -> None:
    """Draw one bounding box + label + track ID onto `frame` in place."""
    x1, y1, x2, y2 = [int(v) for v in box]
    color = color or id_to_color(track_id)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    text = f"ID {track_id} | {label} {conf:.2f}"
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, max(0, y1 - th - baseline - 4)), (x1 + tw + 4, y1), color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + 2, max(12, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_fps(frame: np.ndarray, fps: float) -> None:
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


class FPSCounter:
    """Simple exponential-moving-average FPS counter."""

    def __init__(self, alpha: float = 0.9):
        self.alpha = alpha
        self.fps = 0.0
        self._last = time.time()

    def tick(self) -> float:
        now = time.time()
        dt = now - self._last
        self._last = now
        inst_fps = 1.0 / dt if dt > 0 else 0.0
        self.fps = self.alpha * self.fps + (1 - self.alpha) * inst_fps if self.fps else inst_fps
        return self.fps


def make_video_writer(path: str, fps: float, frame_size: Tuple[int, int]) -> cv2.VideoWriter:
    """Create a cv2.VideoWriter matching the output file extension."""
    ext = path.lower().rsplit(".", 1)[-1]
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if ext == "mp4" else "XVID"))
    return cv2.VideoWriter(path, fourcc, fps if fps > 0 else 25.0, frame_size)
