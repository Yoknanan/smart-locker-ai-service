from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Decision(str, Enum):
    ALLOW = "ALLOW"
    REJECT = "REJECT"
    UNCERTAIN = "UNCERTAIN"


RiskLevel = Literal["low", "medium", "high", "unknown"]


class Detection(BaseModel):
    class_name: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    bbox: tuple[float, float, float, float]


class Metrics(BaseModel):
    preprocessing_ms: float = Field(default=0, ge=0)
    yolo_ms: float = Field(default=0, ge=0)
    gemini_ms: float = Field(default=0, ge=0)
    total_ms: float = Field(default=0, ge=0)


class InspectionResponse(BaseModel):
    request_id: str
    status: Literal["completed"] = "completed"
    decision: Decision
    risk_level: RiskLevel
    alert: bool = Field(default=False, strict=True, description="Policy identified a visible prohibited item")
    detected_items: list[str] = Field(default_factory=list)
    yolo_objects: list[Detection] = Field(default_factory=list)
    reason: str
    metrics: Metrics
