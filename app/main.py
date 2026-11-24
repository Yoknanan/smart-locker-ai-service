from hmac import compare_digest
from io import BytesIO
from time import perf_counter
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, Security, UploadFile
from fastapi.security import APIKeyHeader
from PIL import Image, UnidentifiedImageError

from app.config import Settings
from app.pipeline import Pipeline, mock_inspection
from app.schemas import InspectionResponse

FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


def validate_image(data: bytes, media_type: str | None) -> None:
    if media_type not in FORMATS:
        raise HTTPException(415, "Expected image/jpeg or image/png")
    try:
        with Image.open(BytesIO(data)) as decoded:
            if decoded.format != FORMATS[media_type]:
                raise HTTPException(415, "Image format does not match its content type")
            decoded.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Invalid or corrupt image") from None


def create_app(settings: Settings | None = None, pipeline: Pipeline | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    if settings.mode not in {"mock", "real"}:
        raise ValueError("AI_MODE must be mock or real")
    if settings.gemini_timeout_ms < 1:
        raise ValueError("GEMINI_TIMEOUT_MS must be positive")
    if settings.mode == "real" and pipeline is None:
        pipeline = Pipeline(settings)
    if settings.max_image_bytes < 1:
        raise ValueError("MAX_IMAGE_BYTES must be positive")
    app = FastAPI(title="Smart Locker AI Service", version="1.0")

    def authenticate(key: Annotated[str | None, Security(api_key_header)]) -> None:
        if not settings.api_key or not key or not compare_digest(
            settings.api_key.encode(), key.encode()
        ):
            raise HTTPException(401, "Missing or invalid API key")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post(
        "/api/v1/inspect",
        response_model=InspectionResponse,
        dependencies=[Depends(authenticate)],
        responses={
            400: {"description": "Invalid or corrupt image"},
            401: {"description": "Missing or invalid API key"},
            413: {"description": "Image exceeds size limit"},
            415: {"description": "Unsupported image format"},
        },
    )
    def inspect(
        image: Annotated[UploadFile, File()],
        request_id: Annotated[str | None, Form()] = None,
    ):
        started = perf_counter()
        data = image.file.read(settings.max_image_bytes + 1)
        if len(data) > settings.max_image_bytes:
            raise HTTPException(413, "Image exceeds size limit")
        validate_image(data, image.content_type)
        trace_id = request_id if request_id is not None else str(uuid4())
        if settings.mode == "real":
            return pipeline.inspect(data, trace_id, started)
        return mock_inspection(trace_id, started)

    return app


app = create_app()
