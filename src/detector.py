"""
detector.py
-----------
Thin wrapper around an Ultralytics YOLO model that exposes a simple,
tracker-agnostic interface:

    detector = ObjectDetector("yolov8n.pt")
    detections = detector.detect(frame)   # np.ndarray [N, 6] -> x1,y1,x2,y2,conf,cls_id

Swap in a different detector (e.g. Faster R-CNN via torchvision) by writing a
class with the same `.detect()` signature and `.class_names` dict.
"""

from typing import List, Optional

import numpy as np
from ultralytics import YOLO


class ObjectDetector:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.5,
        img_size: int = 640,
        classes: Optional[List[int]] = None,
        device: Optional[str] = None,
    ):
        """
        Args:
            model_path: path or name of an Ultralytics YOLO checkpoint
                        (e.g. 'yolov8n.pt', 'yolov8s.pt', or a custom-trained .pt)
            conf_threshold: minimum confidence to keep a detection
            iou_threshold: NMS IoU threshold
            img_size: inference resolution
            classes: optional list of COCO class ids to restrict detection to
            device: 'cpu', 'cuda', or None (let ultralytics auto-select)
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.classes = classes
        self.device = device
        self.class_names = self.model.names  # {id: name}

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """
        Run detection on a single BGR frame.

        Returns:
            np.ndarray of shape (N, 6): [x1, y1, x2, y2, confidence, class_id]
            Empty array of shape (0, 6) if nothing was detected.
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )[0]

        if results.boxes is None or len(results.boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)

        boxes = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy().reshape(-1, 1)
        clss = results.boxes.cls.cpu().numpy().reshape(-1, 1)

        return np.hstack([boxes, confs, clss]).astype(np.float32)

    def get_class_name(self, cls_id) -> str:
        return self.class_names.get(int(cls_id), str(int(cls_id)))
