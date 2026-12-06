"""Bounded image loading and video iteration with explicit sampling."""
from contextlib import contextmanager
import math

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image(path, pixel_limit):
    with Image.open(path, formats=["JPEG", "PNG", "WEBP"]) as image:
        if image.width * image.height > pixel_limit:
            raise ValueError("Image exceeds the configured pixel limit.")
        if getattr(image, "is_animated", False):
            raise ValueError("Animated images must be supplied as a video.")
        return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(image).convert("RGB")), cv2.COLOR_RGB2BGR)


@contextmanager
def video_frames(path, limits, stride):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Video could not be decoded.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video does not expose a usable frame rate.")
        declared = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if declared > limits.frames:
            raise ValueError("Video exceeds the configured frame limit.")
        if capture.get(cv2.CAP_PROP_FRAME_WIDTH) * capture.get(cv2.CAP_PROP_FRAME_HEIGHT) > limits.pixels:
            raise ValueError("Video exceeds the configured pixel limit.")

        def frames():
            index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index >= limits.frames:
                    raise ValueError("Video exceeds the configured frame limit.")
                height, width = frame.shape[:2]
                if height * width > limits.pixels:
                    raise ValueError("Video frame exceeds the configured pixel limit.")
                if index % stride == 0:
                    yield index, index / fps, frame
                index += 1
            if math.isfinite(declared) and declared > 0 and index + 1 < declared:
                raise ValueError("Video decoding ended before the declared frame count.")
        yield fps, frames()
    finally:
        capture.release()
