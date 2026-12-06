from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import pytest

from inspection.database import Database, ReviewConflict
from inspection.domain import Detection, Limits, Options
from inspection.registry import Checkpoint
from inspection.reporting import write_bundle
from inspection.service import inspect

MODEL = Checkpoint("runs/test/weights/best.pt", Path("fixture.pt"), "a" * 64, "fixture")
POTHOLE = Detection("pothole", .8, (.2, .2, .7, .7))


def image():
    buffer = BytesIO()
    Image.new("RGB", (32, 32)).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def test_image_review_and_portable_report(tmp_path):
    db = Database(tmp_path)
    job = inspect(db, image(), "../road.png", "R17", MODEL, Options(), predict=lambda *_: (POTHOLE,))
    assert job["source_name"] == "road.png"
    assert job["observations"] == {"pothole": 1}
    assert db.queue(status="pending", route="R17")[0]["id"] == job["id"]
    db.review(job["id"], 0, "reviewed", "Reviewer", "Needs a field check.")
    with pytest.raises(ReviewConflict):
        db.review(job["id"], 0, "dismissed", "Other reviewer", "Stale decision.")
    assert db.get(job["id"])["reviews"][0]["reviewer"] == "Reviewer"
    assert db.queue(status="reviewed", offset=1) == []
    output = BytesIO()
    write_bundle(db, job["id"], output)
    with ZipFile(output) as archive:
        assert set(archive.namelist()) == {"inspection.json", "observations.csv", "annotated.png"}
        assert "pothole" in archive.read("observations.csv").decode()
    with pytest.raises(ValueError):
        db.artifact(job["id"], "../inspections.sqlite3")


def test_size_limit_and_failed_prediction_leave_no_completed_record(tmp_path):
    db = Database(tmp_path)
    with pytest.raises(ValueError, match="byte limit"):
        inspect(db, image(), "sample.png", "R17", MODEL, Options(), limits=Limits(bytes=6))
    def fail(*_):
        raise RuntimeError("fixture")
    with pytest.raises(RuntimeError, match="fixture"):
        inspect(db, image(), "sample.png", "R17", MODEL, Options(), predict=fail)
    assert db.queue() == []
    assert list((tmp_path / "artifacts").iterdir()) == []
    assert not list(tmp_path.glob(".stage-*"))


def test_video_sampling_and_tracks(tmp_path):
    path = tmp_path / "road.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (32, 32))
    assert writer.isOpened()
    for _ in range(6):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()
    db = Database(tmp_path / "store")
    with path.open("rb") as stream:
        job = inspect(db, stream, path.name, "R17", MODEL, Options(stride=2),
                      predict=lambda *_: (POTHOLE,))
    assert job["processed_frames"] == 3
    assert job["observations"] == {"pothole": 3}
    assert job["tracks"] == {"pothole": 1}
    capture = cv2.VideoCapture(str(db.artifact(job["id"], "annotated.mp4")))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 3
    assert capture.get(cv2.CAP_PROP_FPS) == 4
    capture.release()
