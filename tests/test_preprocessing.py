import cv2
import numpy as np
import pytest

from app.preprocessing import preprocess


def encode(image):
    return cv2.imencode(".png", image)[1].tobytes()


def test_resize_and_bgr():
    image = np.empty((800, 1600, 3), dtype=np.uint8)
    image[:] = (240, 120, 80)
    resized, quality = preprocess(encode(image))
    assert resized.shape == (640, 1280, 3)
    assert tuple(resized[0, 0]) == (240, 120, 80)
    assert quality.reason == "Image is too blurry"


def test_dark_image():
    _, quality = preprocess(encode(np.zeros((40, 40), dtype=np.uint8)))
    assert quality.brightness == 0
    assert quality.reason == "Image is too dark"


def test_sharp_image():
    image = np.tile([0, 255], (40, 20)).astype(np.uint8)
    _, quality = preprocess(encode(image))
    assert quality.brightness == 127.5
    assert quality.blur_score >= 50
    assert quality.reason is None


def test_decoder_failure():
    with pytest.raises(ValueError):
        preprocess(b"invalid")
