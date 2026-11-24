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
        result = request_inspection("http://testserver", "example", SAMPLE, "trace")
        assert result is not None
        assert result.request_id == "trace"
        assert not permits_unlock(result, session_and_state_valid=True)
        assert request_inspection("http://testserver", "wrong", SAMPLE, "trace") is None


@pytest.mark.parametrize("body", [b"{}", b'{"request_id":"trace","decision":"ALLOW"}'])
def test_invalid_service_response_blocks_unlock(monkeypatch, body):
    response = Mock(content=body)
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    result = request_inspection("http://testserver", "example", SAMPLE, "trace")
    assert result is None
    assert not permits_unlock(result, session_and_state_valid=True)


def test_allow_still_requires_valid_session_and_matching_trace(monkeypatch):
    from app.schemas import InspectionResponse, Metrics

    result = InspectionResponse(
        request_id="trace", decision="ALLOW", risk_level="low", detected_items=["book"],
        reason="Visible book", metrics=Metrics(),
    )
    response = Mock(content=result.model_dump_json().encode())
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    assert request_inspection("http://testserver", "example", SAMPLE, "wrong") is None
    confirmed = request_inspection("http://testserver", "example", SAMPLE, "trace")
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


def test_defaulted_response_fields_are_required_on_wire(monkeypatch):
    from app.schemas import InspectionResponse, Metrics

    incomplete = InspectionResponse(
        request_id="trace", decision="ALLOW", risk_level="low",
        reason="Visible book", metrics=Metrics(),
    ).model_dump_json(exclude_unset=True)
    response = Mock(content=incomplete.encode())
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    assert request_inspection("http://testserver", "example", SAMPLE, "trace") is None
