from collections import Counter
import tempfile
from pathlib import Path

import cv2
import numpy as np

from application import media


def test_video_roundtrip(monkeypatch):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "in.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (32, 32))
        assert writer.isOpened()
        for level in (20, 90, 150):
            writer.write(np.full((32, 32, 3), level, np.uint8))
        writer.release()
        class Annotated:
            def __init__(self, frame):
                self.frame = frame

            def plot(self):
                return self.frame

        monkeypatch.setattr(media, "classify", lambda result: Counter(pothole=1))
        output, counts = media.annotate_video(path.read_bytes(), ".avi", Annotated, lambda value: None)
        assert b"ftyp" in output[:64]
        assert counts == {"pothole": 3}
