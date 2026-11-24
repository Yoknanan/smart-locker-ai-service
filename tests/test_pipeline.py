from time import perf_counter
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.gemini_service import VisionResult
from app.main import create_app
from app.pipeline import Pipeline
from app.schemas import Decision, Detection


def png(image):
    return cv2.imencode(".png", image)[1].tobytes()


@pytest.fixture
def pipeline():
    pipeline = Pipeline(Settings(api_key="key", mode="real"))
    pipeline.yolo = Mock()
    pipeline.yolo.detect.return_value = []
    pipeline.gemini = Mock()
    pipeline.gemini.analyze.return_value = VisionResult(
        detected_items=["book"], decision="ALLOW", risk_level="low", reason="Visible book",
    )
    return pipeline


@pytest.fixture
def sharp():
    return png(np.tile([0, 255], (40, 20)).astype(np.uint8))


@pytest.mark.parametrize("level", [0, 150])
def test_poor_quality_skips_models(pipeline, level):
    result = pipeline.inspect(png(np.full((40, 40), level, dtype=np.uint8)), "id", perf_counter())
    assert result.decision is Decision.UNCERTAIN
    assert result.metrics.yolo_ms == result.metrics.gemini_ms == 0
    pipeline.yolo.detect.assert_not_called()
    pipeline.gemini.analyze.assert_not_called()


@pytest.mark.parametrize("service", ["gemini", "yolo"])
def test_dependency_failure_is_closed(pipeline, service, sharp, caplog):
    getattr(getattr(pipeline, service), {"gemini": "analyze", "yolo": "detect"}[service]).side_effect = TimeoutError("secret")
    result = pipeline.inspect(sharp, "trace-1", perf_counter())
    assert result.decision is Decision.UNCERTAIN
    assert result.alert is False
    assert "trace-1" in caplog.text
    assert "secret" not in caplog.text
    if service == "yolo":
        pipeline.gemini.analyze.assert_not_called()


def test_real_and_mock_contract_match(pipeline, sharp):
    pipeline.yolo.detect.return_value = [
        Detection(class_name="Book", confidence=0.9, bbox=(0, 0, 40, 40)),
    ]
    headers = {"x-api-key": "key"}
    files = {"image": ("book.png", sharp, "image/png")}
    with TestClient(create_app(Settings(api_key="key", mode="real"), pipeline)) as real:
        response = real.post("/api/v1/inspect", headers=headers, files=files)
    with TestClient(create_app(Settings(api_key="key"))) as mock:
        comparison = mock.post("/api/v1/inspect", headers=headers, files=files)
    assert response.status_code == comparison.status_code == 200
    body = response.json()
    assert body.keys() == comparison.json().keys()
    assert body["decision"] == "allow"
    assert body["item_name"] == "book"
    assert body["detections"] == [{"class": "book", "confidence": 0.9}]
    assert pipeline.gemini.analyze.call_args.args[0].startswith(b"\xff\xd8")


@pytest.mark.parametrize(
    ("item", "decision", "expected_decision"),
    [
        ("knife", "REJECT", "reject"),
        ("lighter", "REJECT", "reject"),
        ("banana", "ALLOW", "allow"),
        ("banana", "REJECT", "uncertain"),
        ("closed bag", "UNCERTAIN", "uncertain"),
    ],
)
def test_policy_decision_on_wire(pipeline, sharp, item, decision, expected_decision):
    pipeline.gemini.analyze.return_value = VisionResult(
        detected_items=[item], decision=decision,
        risk_level="low" if decision == "ALLOW" else "high", reason="Test evidence",
    )
    with TestClient(create_app(Settings(api_key="key", mode="real"), pipeline)) as client:
        result = client.post(
            "/api/v1/inspect",
            headers={"x-api-key": "key"},
            files={"image": ("sample.png", sharp, "image/png")},
        )
    assert result.status_code == 200
    assert result.json()["decision"] == expected_decision
    assert result.json()["item_name"] == item


def test_busy_pipeline_is_closed(pipeline, sharp):
    with pipeline.capacity:
        result = pipeline.inspect(sharp, "busy", perf_counter())
    assert result.decision is Decision.UNCERTAIN
    assert "busy" in result.reason
    pipeline.yolo.detect.assert_not_called()
