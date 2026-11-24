from types import SimpleNamespace
import sys
from unittest.mock import Mock

import numpy as np

from app.yolo_service import YoloService


def test_loads_once_and_maps_boxes(monkeypatch):
    result = SimpleNamespace(
        names={0: "book"},
        boxes=SimpleNamespace(
            cls=np.array([0]), conf=np.array([0.9]), xyxy=np.array([[1.0, 2.0, 3.0, 4.0]])
        ),
    )
    model = Mock()
    model.predict.return_value = [result]
    factory = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=factory))
    service = YoloService("configured.pt")
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    for _ in range(2):
        assert service.detect(image)[0].model_dump(mode="json") == {
            "class_name": "book", "confidence": 0.9, "bbox": [1.0, 2.0, 3.0, 4.0]
        }
    factory.assert_called_once_with("configured.pt")
    model.predict.assert_called_with(image, imgsz=640, conf=0.25, verbose=False)
    assert model.predict.call_count == 2
