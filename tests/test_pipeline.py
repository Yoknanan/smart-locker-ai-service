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
from app.schemas import Decision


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
    headers = {"x-api-key": "key"}
    files = {"image": ("book.png", sharp, "image/png")}
    data = {"request_id": "trace-1"}
    with TestClient(create_app(Settings(api_key="key", mode="real"), pipeline)) as real:
        response = real.post("/api/v1/inspect", headers=headers, files=files, data=data)
    with TestClient(create_app(Settings(api_key="key"))) as mock:
        comparison = mock.post("/api/v1/inspect", headers=headers, files=files, data=data)
    assert response.status_code == comparison.status_code == 200
    body = response.json()
    assert body.keys() == comparison.json().keys()
    assert body["metrics"].keys() == comparison.json()["metrics"].keys()
    assert body["decision"] == "ALLOW"
    assert body["alert"] is False
    assert body["request_id"] == "trace-1"
    assert pipeline.gemini.analyze.call_args.args[0].startswith(b"\xff\xd8")


@pytest.mark.parametrize(
    ("item", "decision", "expected_decision", "expected_alert"),
    [
        ("knife", "REJECT", "REJECT", True),
        ("banana", "ALLOW", "ALLOW", False),
        ("banana", "REJECT", "UNCERTAIN", False),
        ("closed bag", "UNCERTAIN", "UNCERTAIN", False),
    ],
)
def test_hazard_alert_on_wire(pipeline, sharp, item, decision, expected_decision, expected_alert):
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
    assert result.json()["alert"] is expected_alert


def test_busy_pipeline_is_closed(pipeline, sharp):
    with pipeline.capacity:
        result = pipeline.inspect(sharp, "busy", perf_counter())
    assert result.decision is Decision.UNCERTAIN
    assert "busy" in result.reason
    pipeline.yolo.detect.assert_not_called()
