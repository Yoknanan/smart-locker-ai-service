from io import BytesIO
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings, V1_MAX_IMAGE_BYTES
from app.main import create_app

HEADERS = {"x-api-key": "test-secret"}
PATH = "/api/v1/inspect"


def image_bytes(fmt):
    with BytesIO() as output:
        Image.new("RGB", (40, 30), "white").save(output, fmt)
        return output.getvalue()


@pytest.fixture
def client():
    with TestClient(create_app(Settings(api_key=HEADERS["x-api-key"]))) as test_client:
        yield test_client


def submit(client, payload, media_type="image/jpeg", headers=HEADERS, **kwargs):
    return client.post(PATH, files={"image": ("image", payload, media_type)}, headers=headers, **kwargs)


def test_health_and_docs(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/docs").status_code == 200
    openapi = client.get("/openapi.json").json()
    operation = openapi["paths"][PATH]["post"]
    assert operation["security"] == [{"APIKeyHeader": []}]
    assert "multipart/form-data" in operation["requestBody"]["content"]
    upload = openapi["components"]["schemas"]["InspectionUpload"]
    assert upload["required"] == ["image"]
    assert upload["additionalProperties"] is False
    assert upload["properties"]["image"]["format"] == "binary"


@pytest.mark.parametrize(("fmt", "media_type"), [("JPEG", "image/jpeg"), ("PNG", "image/png")])
def test_mock_contract(client, fmt, media_type):
    response = submit(client, image_bytes(fmt), media_type)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"item_name", "detections", "risk_level", "decision", "reason", "processing_time_ms"}
    assert body["item_name"] == "Unknown item"
    assert body["decision"] == "uncertain"
    assert body["risk_level"] == "medium"
    assert body["detections"] == []
    assert "mock" in body["reason"].lower()
    assert isinstance(body["processing_time_ms"], int)
    assert body["processing_time_ms"] >= 0


def test_rejects_extra_form_field(client):
    response = submit(client, image_bytes("JPEG"), data={"request_id": "legacy-id"})
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)


@pytest.mark.parametrize("headers", [{}, {"x-api-key": "wrong"}])
def test_requires_correct_key(client, headers):
    assert submit(client, image_bytes("JPEG"), headers=headers).status_code == 401


@pytest.mark.parametrize(
    ("data", "mime", "status"),
    [
        (b"\xff\xd8\xffcorrupt", "image/jpeg", 422),
        (image_bytes("JPEG")[:-10], "image/jpeg", 422),
        (image_bytes("GIF"), "image/jpeg", 415),
        (image_bytes("PNG"), "image/jpeg", 415),
        (image_bytes("JPEG"), "text/plain", 415),
        (b"x" * (V1_MAX_IMAGE_BYTES + 1), "image/jpeg", 413),
    ],
)
def test_invalid_images(client, data, mime, status):
    response = submit(client, data, mime)
    assert response.status_code == status
    assert isinstance(response.json()["detail"], str)


def test_missing_image(client):
    assert client.post(PATH, headers=HEADERS, data={"request_id": "INS-001"}).status_code == 422


def test_accepts_exact_image_size_limit(client):
    jpeg = image_bytes("JPEG")
    jpeg += b"\0" * (V1_MAX_IMAGE_BYTES - len(jpeg))
    assert submit(client, jpeg).status_code == 200


def test_unconfigured_service_key_fails_closed():
    with TestClient(create_app(Settings(api_key=""))) as client:
        assert submit(client, image_bytes("JPEG")).status_code == 401


def test_unexpected_inspection_error_returns_string_detail():
    pipeline = Mock()
    pipeline.inspect.side_effect = RuntimeError("private dependency error")
    with TestClient(create_app(Settings(api_key=HEADERS["x-api-key"], mode="real"), pipeline)) as client:
        response = submit(client, image_bytes("JPEG"))
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal inspection error"}
