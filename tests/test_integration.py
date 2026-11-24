import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from examples.backend_client import permits_unlock, request_inspection

SAMPLE = Path(__file__).resolve().parents[1] / "sample_images" / "book.jpg"


def test_backend_client_against_mock(monkeypatch):
    with TestClient(create_app(Settings(api_key="example"))) as api:
        def post(url, **kwargs):
            assert kwargs.pop("timeout") == 30
            reply = api.post(url, **kwargs)
            response = requests.Response()
            response.status_code = reply.status_code
            response._content = reply.content
            return response

        monkeypatch.setattr(requests, "post", post)
        result = request_inspection("http://testserver", "example", SAMPLE)
        assert result is not None
        assert result.decision == "uncertain"
        assert not permits_unlock(result, session_and_state_valid=True)
        assert request_inspection("http://testserver", "wrong", SAMPLE) is None


@pytest.mark.parametrize("body", [b"{}", b'{"request_id":"trace","decision":"ALLOW"}'])
def test_invalid_service_response_blocks_unlock(monkeypatch, body):
    response = Mock(content=body)
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    result = request_inspection("http://testserver", "example", SAMPLE)
    assert result is None
    assert not permits_unlock(result, session_and_state_valid=True)


def test_allow_still_requires_valid_session(monkeypatch):
    from app.schemas import InspectionResult

    result = InspectionResult(
        item_name="book", detections=[], decision="allow", risk_level="low",
        reason="Visible book", processing_time_ms=12,
    )
    response = Mock(content=result.model_dump_json().encode())
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    confirmed = request_inspection("http://testserver", "example", SAMPLE)
    assert confirmed is not None
    assert not permits_unlock(confirmed, session_and_state_valid=False)
    assert permits_unlock(confirmed, session_and_state_valid=True)


@pytest.mark.skipif(os.getenv("RUN_LIVE_GEMINI") != "1", reason="requires opt-in and a Gemini key")
def test_live_gemini():
    from app.gemini_service import GeminiService, VisionResult

    settings = Settings.from_env()
    assert settings.gemini_key, "Set GEMINI_API_KEY before running a live test"
    service = GeminiService(settings.gemini_key, settings.gemini_model, settings.gemini_timeout_ms)
    assert isinstance(service.analyze(SAMPLE.read_bytes(), []), VisionResult)


def test_missing_processing_time_is_rejected(monkeypatch):
    response = Mock(content=b'{"item_name":"book","detections":[],"decision":"allow","risk_level":"low","reason":"Visible book"}')
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    assert request_inspection("http://testserver", "example", SAMPLE) is None
