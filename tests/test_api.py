from io import BytesIO
from uuid import UUID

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
    operation = client.get("/openapi.json").json()["paths"][PATH]["post"]
    assert operation["security"] == [{"APIKeyHeader": []}]
    assert "multipart/form-data" in operation["requestBody"]["content"]


@pytest.mark.parametrize(("fmt", "media_type"), [("JPEG", "image/jpeg"), ("PNG", "image/png")])
def test_mock_contract(client, fmt, media_type):
    response = submit(client, image_bytes(fmt), media_type, data={"request_id": "INS-001"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "request_id", "status", "decision", "risk_level", "detected_items",
        "yolo_objects", "reason", "metrics", "alert",
    }
    assert body["request_id"] == "INS-001"
    assert body["status"] == "completed"
    assert body["decision"] == "UNCERTAIN"
    assert body["risk_level"] == "unknown"
    assert body["alert"] is False
    assert body["detected_items"] == body["yolo_objects"] == []
    assert "mock" in body["reason"].lower()
    assert set(body["metrics"]) == {"preprocessing_ms", "yolo_ms", "gemini_ms", "total_ms"}
    assert all(value >= 0 for value in body["metrics"].values())


def test_generates_request_id(client):
    response = submit(client, image_bytes("JPEG"))
    assert response.status_code == 200
    assert UUID(response.json()["request_id"]).version == 4


@pytest.mark.parametrize("headers", [{}, {"x-api-key": "wrong"}])
def test_requires_correct_key(client, headers):
    assert submit(client, image_bytes("JPEG"), headers=headers).status_code == 401


@pytest.mark.parametrize(
    ("data", "mime", "status"),
    [
        (b"\xff\xd8\xffcorrupt", "image/jpeg", 400),
        (image_bytes("JPEG")[:-10], "image/jpeg", 400),
        (image_bytes("GIF"), "image/jpeg", 415),
        (image_bytes("PNG"), "image/jpeg", 415),
        (image_bytes("JPEG"), "text/plain", 415),
        (b"x" * (V1_MAX_IMAGE_BYTES + 1), "image/jpeg", 413),
    ],
)
def test_invalid_images(client, data, mime, status):
    assert submit(client, data, mime).status_code == status


def test_missing_image(client):
    assert client.post(PATH, headers=HEADERS, data={"request_id": "INS-001"}).status_code == 422


def test_accepts_exact_image_size_limit(client):
    jpeg = image_bytes("JPEG")
    jpeg += b"\0" * (V1_MAX_IMAGE_BYTES - len(jpeg))
    assert submit(client, jpeg).status_code == 200


def test_unconfigured_service_key_fails_closed():
    with TestClient(create_app(Settings(api_key=""))) as client:
        assert submit(client, image_bytes("JPEG")).status_code == 401
