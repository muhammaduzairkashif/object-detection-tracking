"""
test_sort_tracker.py
---------------------
Lightweight sanity tests for the SORT tracker that don't require a webcam,
video file, or YOLO weights. Run with:

    python -m pytest tests/
or
    python tests/test_sort_tracker.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sort_tracker import Sort, iou_batch  # noqa: E402


def test_iou_batch_identical_boxes():
    box = np.array([[0, 0, 10, 10]], dtype=np.float32)
    iou = iou_batch(box, box)
    assert np.isclose(iou[0, 0], 1.0)


def test_iou_batch_no_overlap():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[100, 100, 110, 110]], dtype=np.float32)
    iou = iou_batch(a, b)
    assert np.isclose(iou[0, 0], 0.0)


def test_track_id_persists_across_frames():
    tracker = Sort(max_age=5, min_hits=1, iou_threshold=0.3)

    dets_f1 = np.array([[100, 100, 200, 200, 0.9, 0]])
    out1 = tracker.update(dets_f1)
    assert len(out1) == 1
    track_id = out1[0][4]

    # object moves slightly -> should keep the same ID
    dets_f2 = np.array([[105, 102, 205, 202, 0.88, 0]])
    out2 = tracker.update(dets_f2)
    assert len(out2) == 1
    assert out2[0][4] == track_id


def test_new_object_gets_new_id():
    # A brand-new track needs one extra frame of confirmation (hit_streak)
    # before SORT reports it, matching standard SORT behavior.
    tracker = Sort(max_age=5, min_hits=1, iou_threshold=0.3)
    tracker.update(np.array([[0, 0, 50, 50, 0.9, 0]]))
    tracker.update(np.array([[0, 0, 50, 50, 0.9, 0], [500, 500, 550, 550, 0.9, 0]]))
    out = tracker.update(
        np.array([[0, 0, 50, 50, 0.9, 0], [500, 500, 550, 550, 0.9, 0]])
    )
    ids = sorted(out[:, 4])
    assert len(ids) == 2
    assert ids[0] != ids[1]


if __name__ == "__main__":
    test_iou_batch_identical_boxes()
    test_iou_batch_no_overlap()
    test_track_id_persists_across_frames()
    test_new_object_gets_new_id()
    print("All tests passed.")
