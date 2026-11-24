import json
import logging
from threading import Lock
from time import perf_counter

import cv2

from app.config import Settings
from app.decision import Outcome, decide, uncertain
from app.gemini_service import GeminiService
from app.preprocessing import preprocess
from app.schemas import InspectionResponse, Metrics
from app.yolo_service import YoloService

logger = logging.getLogger(__name__)


def elapsed(started: float) -> float:
    return (perf_counter() - started) * 1000


def response(request_id: str, outcome: Outcome, metrics: Metrics, **evidence) -> InspectionResponse:
    return InspectionResponse(
        request_id=request_id,
        decision=outcome.decision,
        risk_level=outcome.risk_level,
        alert=outcome.alert,
        reason=outcome.reason,
        metrics=metrics,
        **evidence,
    )


def mock_inspection(request_id: str, started: float) -> InspectionResponse:
    return response(
        request_id,
        uncertain("Mock mode: AI inspection was not performed"),
        Metrics(total_ms=elapsed(started)),
    )


class Pipeline:
    def __init__(self, settings: Settings):
        self.yolo = YoloService(settings.yolo_model)
        self.gemini = (
            GeminiService(settings.gemini_key, settings.gemini_model, settings.gemini_timeout_ms)
            if settings.gemini_key else None
        )
        self.capacity = Lock()

    def inspect(self, data: bytes, request_id: str, started: float) -> InspectionResponse:
        metrics = Metrics()
        if not self.capacity.acquire(blocking=False):
            return response(request_id, uncertain("AI inspection capacity is busy"),
                            Metrics(total_ms=elapsed(started)))
        detections = []
        vision = None
        quality = None
        stage = "preprocessing"
        stage_started = perf_counter()
        try:
            image, quality = preprocess(data)
            metrics.preprocessing_ms = elapsed(stage_started)
            if not quality.reason and self.gemini is not None:
                stage = "yolo"
                stage_started = perf_counter()
                detections = self.yolo.detect(image)
                metrics.yolo_ms = elapsed(stage_started)
                stage = "gemini"
                stage_started = perf_counter()
                success, jpeg = cv2.imencode(".jpg", image)
                if not success:
                    raise ValueError("JPEG encoding failed")
                vision = self.gemini.analyze(jpeg.tobytes(), detections)
                metrics.gemini_ms = elapsed(stage_started)
        except Exception as error:
            setattr(metrics, f"{stage}_ms", elapsed(stage_started))
            logger.warning("%s", json.dumps({
                "event": "inspection_stage_failure", "request_id": request_id,
                "stage": stage, "error_type": type(error).__name__,
            }))
        finally:
            self.capacity.release()

        outcome = decide(quality, detections, vision) if quality else uncertain("Image preprocessing failed")
        metrics.total_ms = elapsed(started)
        logger.info("%s", json.dumps({
            "event": "inspection_completed", "request_id": request_id,
            "decision": outcome.decision.value, "metrics": metrics.model_dump(),
            "alert": outcome.alert,
            "brightness": quality.brightness if quality else None,
            "blur_score": quality.blur_score if quality else None,
        }))
        return response(
            request_id, outcome, metrics, yolo_objects=detections,
            detected_items=vision.detected_items if vision else [],
        )
