import pytest

from app.decision import decide
from app.gemini_service import VisionResult
from app.preprocessing import ImageQuality
from app.schemas import Decision, Detection


@pytest.mark.parametrize(
    ("items", "vision_decision", "risk", "labels", "expected"),
    [
        (["book"], "ALLOW", "low", [], Decision.ALLOW),
        (["banana"], "ALLOW", "low", ["banana"], Decision.ALLOW),
        (["umbrella"], "ALLOW", "low", [], Decision.ALLOW),
        (["book", "shirt"], "ALLOW", "low", ["book"], Decision.ALLOW),
        ([], "ALLOW", "low", [], Decision.UNCERTAIN),
        (["closed bag"], "ALLOW", "low", [], Decision.UNCERTAIN),
        (["knife"], "ALLOW", "low", ["knife"], Decision.UNCERTAIN),
        (["book"], "ALLOW", "low", ["backpack"], Decision.UNCERTAIN),
        (["book"], "ALLOW", "low", ["knife"], Decision.UNCERTAIN),
        (["book"], "ALLOW", "high", [], Decision.UNCERTAIN),
        (["scissors"], "REJECT", "high", [], Decision.REJECT),
        (["book"], "REJECT", "high", [], Decision.UNCERTAIN),
        (["knife"], "UNCERTAIN", "unknown", [], Decision.UNCERTAIN),
    ],
)
def test_policy(items, vision_decision, risk, labels, expected):
    vision = VisionResult(detected_items=items, decision=vision_decision, risk_level=risk, reason="test")
    detections = [Detection(class_name=label, confidence=0.9, bbox=(0, 0, 4, 4)) for label in labels]
    assert decide(ImageQuality(100, 100), detections, vision).decision is expected


def test_quality_and_missing_vision_fail_closed():
    vision = VisionResult(detected_items=["book"], decision="ALLOW", risk_level="low", reason="test")
    assert decide(ImageQuality(0, 0, "Dark"), [], vision).reason == "Dark"
    assert decide(ImageQuality(100, 100), [], None).decision is Decision.UNCERTAIN
