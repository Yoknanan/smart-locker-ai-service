import logging
from hmac import compare_digest
from io import BytesIO
from time import perf_counter
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Form, HTTPException, Request, Security, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.pipeline import Pipeline, mock_inspection
from app.schemas import Error, Health, InspectionResult

FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)
logger = logging.getLogger(__name__)


class InspectionUpload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: UploadFile = Field(description="JPEG or PNG image", json_schema_extra={"format": "binary"})


def validate_image(data: bytes, media_type: str | None) -> None:
    if media_type not in FORMATS:
        raise HTTPException(415, "Expected image/jpeg or image/png")
    try:
        with Image.open(BytesIO(data)) as decoded:
            if decoded.format != FORMATS[media_type]:
                raise HTTPException(415, "Image format does not match its content type")
            decoded.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "Invalid or corrupt image") from None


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
    app = FastAPI(title="SmartLocker AI Inspection API", version="1.0.0")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _error: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": "Expected one multipart image field"})

    def authenticate(key: Annotated[str | None, Security(api_key_header)]) -> None:
        if not settings.api_key or not key or not compare_digest(
            settings.api_key.encode(), key.encode()
        ):
            raise HTTPException(401, "Missing or invalid API key")

    @app.get("/health", response_model=Health, operation_id="health", summary="Liveness probe")
    def health():
        return {"status": "ok"}

    @app.post(
        "/api/v1/inspect",
        response_model=InspectionResult,
        operation_id="inspect",
        summary="Inspect one item photo",
        dependencies=[Depends(authenticate)],
        responses={
            401: {"model": Error, "description": "Missing or invalid API key"},
            413: {"model": Error, "description": "Image exceeds size limit"},
            415: {"model": Error, "description": "Unsupported image format"},
            422: {"model": Error, "description": "Invalid multipart request or corrupt image"},
            500: {"model": Error, "description": "Internal inspection error"},
        },
    )
    def inspect(
        upload: Annotated[InspectionUpload, Form(media_type="multipart/form-data")],
    ):
        started = perf_counter()
        image = upload.image
        data = image.file.read(settings.max_image_bytes + 1)
        if len(data) > settings.max_image_bytes:
            raise HTTPException(413, "Image exceeds size limit")
        validate_image(data, image.content_type)
        trace_id = str(uuid4())
        try:
            result = (
                pipeline.inspect(data, trace_id, started)
                if pipeline is not None else mock_inspection(trace_id, started)
            )
            return InspectionResult.from_inspection(result)
        except Exception as error:
            logger.error("Inspection failed request_id=%s error_type=%s", trace_id, type(error).__name__)
            raise HTTPException(500, "Internal inspection error") from None

    return app


app = create_app()
