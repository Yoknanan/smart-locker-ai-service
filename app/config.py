import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

V1_MAX_IMAGE_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    mode: str = "mock"
    max_image_bytes: int = V1_MAX_IMAGE_BYTES
    yolo_model: str = "yolo26n.pt"
    gemini_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_ms: int = 15_000

    @classmethod
    def from_env(cls):
        load_dotenv()
        return cls(
            api_key=os.getenv("AI_SERVICE_API_KEY", ""),
            mode=os.getenv("AI_MODE", "mock"),
            yolo_model=os.getenv("YOLO_MODEL", "yolo26n.pt"),
            gemini_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            gemini_timeout_ms=int(os.getenv("GEMINI_TIMEOUT_MS", "15000")),
            max_image_bytes=min(
                V1_MAX_IMAGE_BYTES, int(os.getenv("MAX_IMAGE_BYTES", V1_MAX_IMAGE_BYTES))
            ),
        )
