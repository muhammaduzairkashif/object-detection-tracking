"""
sort_tracker.py
----------------
A from-scratch implementation of SORT (Simple Online and Realtime Tracking).

Each tracked object is modeled with a constant-velocity Kalman Filter over
the state [cx, cy, s, r, vcx, vcy, vs], where:
    cx, cy = bounding box center
    s      = scale (area)
    r      = aspect ratio (kept constant)
    v*     = corresponding velocities

Frame-to-frame association between predicted tracks and new detections is
solved as a linear assignment problem (Hungarian algorithm) on an IoU cost
matrix.

Reference algorithm: Bewley et al., "Simple Online and Realtime Tracking", 2016.
This module is an original implementation of that algorithm for this project.
"""

from typing import List

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """Convert [x1,y1,x2,y2] -> [cx,cy,s,r] state vector."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    s = w * h
    r = w / float(h + 1e-6)
    return np.array([cx, cy, s, r]).reshape((4, 1))


def z_to_bbox(z: np.ndarray) -> np.ndarray:
    """Convert [cx,cy,s,r] state vector -> [x1,y1,x2,y2]."""
    w = np.sqrt(max(z[2] * z[3], 0.0))
    h = z[2] / (w + 1e-6)
    return np.array(
        [z[0] - w / 2.0, z[1] - h / 2.0, z[0] + w / 2.0, z[1] + h / 2.0]
    ).reshape((1, 4))


def iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized IoU between two sets of [x1,y1,x2,y2] boxes -> matrix (A, B)."""
    boxes_a = np.expand_dims(boxes_a, 1)  # (A, 1, 4)
    boxes_b = np.expand_dims(boxes_b, 0)  # (1, B, 4)

    xx1 = np.maximum(boxes_a[..., 0], boxes_b[..., 0])
    yy1 = np.maximum(boxes_a[..., 1], boxes_b[..., 1])
    xx2 = np.minimum(boxes_a[..., 2], boxes_b[..., 2])
    yy2 = np.minimum(boxes_a[..., 3], boxes_b[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h

    area_a = (boxes_a[..., 2] - boxes_a[..., 0]) * (boxes_a[..., 3] - boxes_a[..., 1])
    area_b = (boxes_b[..., 2] - boxes_b[..., 0]) * (boxes_b[..., 3] - boxes_b[..., 1])
    union = area_a + area_b - inter + 1e-6

    return inter / union


class KalmanBoxTracker:
    """A single tracked object represented by a constant-velocity Kalman Filter."""

    count = 0

    def __init__(self, bbox: np.ndarray, cls_id: int, conf: float):
        # State: [cx, cy, s, r, vcx, vcy, vs]  (7-dim), measurement: [cx, cy, s, r]
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        self.kf.F = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 1],
            ]
        )
        self.kf.H = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
            ]
        )

        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0  # high uncertainty on initial velocities
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = bbox_to_z(bbox)

        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1

        self.time_since_update = 0
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

        self.cls_id = cls_id
        self.conf = conf

    def update(self, bbox: np.ndarray, cls_id: int, conf: float):
        """Update the tracker's state with an observed (matched) bounding box."""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.cls_id = cls_id
        self.conf = conf
        self.kf.update(bbox_to_z(bbox))

    def predict(self) -> np.ndarray:
        """Advance the state one time step and return the predicted bbox."""
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return z_to_bbox(self.kf.x)

    def get_state(self) -> np.ndarray:
        return z_to_bbox(self.kf.x)


class Sort:
    """
    Multi-object tracker. Call `update(detections)` once per frame with the
    latest detections; returns an array of active tracks.
    """

    def __init__(self, max_age: int = 20, min_hits: int = 3, iou_threshold: float = 0.3):
        """
        Args:
            max_age: frames a track is kept alive without a matching detection
            min_hits: consecutive matches required before a track is reported
            iou_threshold: minimum IoU to consider a detection<->track match
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0

    def update(self, detections: np.ndarray) -> np.ndarray:
        """
        Args:
            detections: np.ndarray (N, 6) -> [x1,y1,x2,y2,conf,cls_id]. Can be empty.

        Returns:
            np.ndarray (M, 7) -> [x1,y1,x2,y2,track_id,conf,cls_id] for active tracks.
        """
        self.frame_count += 1
        if detections is None or len(detections) == 0:
            detections = np.empty((0, 6))

        # Predict new locations for existing trackers
        predicted_boxes = np.zeros((len(self.trackers), 4))
        to_delete = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()[0]
            predicted_boxes[t] = pos
            if np.any(np.isnan(pos)):
                to_delete.append(t)

        for t in reversed(to_delete):
            self.trackers.pop(t)
            predicted_boxes = np.delete(predicted_boxes, t, axis=0)

        matched, unmatched_dets, unmatched_trks = self._associate(
            detections[:, :4] if len(detections) else np.empty((0, 4)),
            predicted_boxes,
        )

        # Update matched trackers with observed detections
        for det_idx, trk_idx in matched:
            self.trackers[trk_idx].update(
                detections[det_idx, :4], detections[det_idx, 5], detections[det_idx, 4]
            )

        # Create new trackers for unmatched detections
        for det_idx in unmatched_dets:
            trk = KalmanBoxTracker(
                detections[det_idx, :4], detections[det_idx, 5], detections[det_idx, 4]
            )
            self.trackers.append(trk)

        # Build output and prune dead tracks
        results = []
        for i in range(len(self.trackers) - 1, -1, -1):
            trk = self.trackers[i]
            bbox = trk.get_state()[0]
            if trk.time_since_update < 1 and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                results.append(
                    np.concatenate((bbox, [trk.id, trk.conf, trk.cls_id]))
                )
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        if len(results) == 0:
            return np.empty((0, 7))
        return np.array(results)[::-1]  # restore chronological insertion order

    def _associate(self, detections: np.ndarray, tracks: np.ndarray):
        """Match detections to tracks using IoU + Hungarian algorithm."""
        if len(tracks) == 0:
            return [], list(range(len(detections))), []
        if len(detections) == 0:
            return [], [], list(range(len(tracks)))

        iou_matrix = iou_batch(detections, tracks)

        if min(iou_matrix.shape) > 0:
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            matched_indices = np.array(list(zip(row_ind, col_ind)))
        else:
            matched_indices = np.empty((0, 2), dtype=int)

        unmatched_dets = [d for d in range(len(detections)) if d not in matched_indices[:, 0]]
        unmatched_trks = [t for t in range(len(tracks)) if t not in matched_indices[:, 1]]

        matches = []
        for d, t in matched_indices:
            if iou_matrix[d, t] < self.iou_threshold:
                unmatched_dets.append(d)
                unmatched_trks.append(t)
            else:
                matches.append((d, t))

        return matches, unmatched_dets, unmatched_trks
