from threading import Lock

import numpy as np

from app.schemas import Detection


class YoloService:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        self.lock = Lock()

    def detect(self, image: np.ndarray) -> list[Detection]:
        with self.lock:
            if self.model is None:
                from ultralytics import YOLO

                self.model = YOLO(self.model_name)
            result = self.model.predict(image, imgsz=640, conf=0.25, verbose=False)[0]
            boxes = result.boxes
            if boxes is None:
                return []
            return [
                Detection(class_name=result.names[int(label)], confidence=score, bbox=coords)
                for label, score, coords in zip(
                    boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
                )
            ]
