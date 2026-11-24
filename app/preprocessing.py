from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ImageQuality:
    brightness: float
    blur_score: float
    reason: str | None = None


def preprocess(
    data: bytes, min_brightness: float = 50, min_blur_score: float = 50
) -> tuple[np.ndarray, ImageQuality]:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("OpenCV could not decode image")
    height, width = image.shape[:2]
    if max(height, width) > 1280:
        scale = 1280 / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    reason = None
    if brightness < min_brightness:
        reason = "Image is too dark"
    elif blur_score < min_blur_score:
        reason = "Image is too blurry"
    return image, ImageQuality(brightness, blur_score, reason)
