"""Main Backend integration example. This module does not control the locker."""

from pathlib import Path

import requests
from pydantic import ValidationError

from app.schemas import Decision, InspectionResponse, Metrics

MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def request_inspection(
    base_url: str, api_key: str, image: Path, request_id: str,
) -> InspectionResponse | None:
    try:
        with image.open("rb") as source:
            response = requests.post(
                f"{base_url.rstrip('/')}/api/v1/inspect",
                headers={"x-api-key": api_key},
                files={"image": (image.name, source, MEDIA_TYPES[image.suffix.lower()])},
                data={"request_id": request_id},
                timeout=30,
            )
        response.raise_for_status()
        result = InspectionResponse.model_validate_json(response.content)
    except (requests.RequestException, OSError, KeyError, ValidationError):
        return None
    if (
        result.request_id != request_id
        or not (set(InspectionResponse.model_fields) - {"alert"}) <= result.model_fields_set
        or result.metrics.model_fields_set != set(Metrics.model_fields)
    ):
        return None
    return result


def permits_unlock(result: InspectionResponse | None, *, session_and_state_valid: bool) -> bool:
    return (
        session_and_state_valid
        and result is not None
        and result.decision is Decision.ALLOW
        and not result.alert
    )
