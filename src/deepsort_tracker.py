"""
deepsort_tracker.py
--------------------
Thin adapter around the `deep-sort-realtime` package so it exposes the same
`.update(detections, frame) -> np.ndarray [x1,y1,x2,y2,track_id,conf,cls_id]`
shape as `src.sort_tracker.Sort`, letting main.py switch trackers with a
single CLI flag.

Deep SORT augments motion-based (Kalman filter) tracking with a learned
appearance embedding, which makes it more robust to occlusions and reduces
ID switches compared to plain SORT, at the cost of extra compute per frame.
"""

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort


class DeepSortTracker:
    def __init__(self, max_age: int = 30, n_init: int = 3):
        self.tracker = DeepSort(max_age=max_age, n_init=n_init)

    def update(self, detections: np.ndarray, frame: np.ndarray) -> np.ndarray:
        """
        Args:
            detections: (N, 6) -> [x1,y1,x2,y2,conf,cls_id]
            frame: current BGR frame (needed for the appearance embedder)

        Returns:
            (M, 7) -> [x1,y1,x2,y2,track_id,conf,cls_id]
        """
        ds_input = []
        for x1, y1, x2, y2, conf, cls_id in detections:
            w, h = x2 - x1, y2 - y1
            ds_input.append(([x1, y1, w, h], float(conf), int(cls_id)))

        tracks = self.tracker.update_tracks(ds_input, frame=frame)

        results = []
        for trk in tracks:
            if not trk.is_confirmed():
                continue
            x1, y1, x2, y2 = trk.to_ltrb()
            results.append(
                [x1, y1, x2, y2, int(trk.track_id), trk.det_conf or 0.0, trk.det_class or 0]
            )

        if not results:
            return np.empty((0, 7))
        return np.array(results)
