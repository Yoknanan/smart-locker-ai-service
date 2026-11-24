from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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


class GatewayDetection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    label: str = Field(alias="class", min_length=1, max_length=64)
    confidence: float = Field(ge=0, le=1)


class InspectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    item_name: str = Field(min_length=1, max_length=120)
    detections: list[GatewayDetection] = Field(max_length=50)
    risk_level: Literal["low", "medium", "high"]
    decision: Literal["allow", "reject", "uncertain"]
    reason: str = Field(max_length=500)
    processing_time_ms: int = Field(ge=0)

    @classmethod
    def from_inspection(cls, result: InspectionResponse) -> "InspectionResult":
        labels = result.detected_items or [item.class_name for item in result.yolo_objects]
        name = ", ".join(dict.fromkeys(label.strip() for label in labels if label.strip()))
        return cls(
            item_name=(name or "Unknown item")[:120],
            detections=[
                GatewayDetection.model_validate({
                    "class": item.class_name.lower()[:64], "confidence": item.confidence,
                })
                for item in sorted(result.yolo_objects, key=lambda item: item.confidence, reverse=True)[:50]
            ],
            risk_level="medium" if result.risk_level == "unknown" else result.risk_level,
            decision=result.decision.value.lower(),
            reason=result.reason[:500],
            processing_time_ms=round(result.metrics.total_ms),
        )


class Error(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detail: str = Field(max_length=500)


class Health(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
