from dataclasses import replace
from pathlib import Path

import pytest

from evaluation.diagnostic_data import box_size
from evaluation.matching import match
from inspection.cli import paths
from inspection.domain import Detection, Options
from inspection.registry import discover, identify
from inspection.tracking import TrackAssociator

DETECTION = Detection("alligator_crack", .8, (.1, .1, .5, .5))


def test_matching_is_one_to_one_and_class_aware():
    targets = [("pothole", DETECTION.box, "medium")]
    assert match((DETECTION,), targets) == []
    assert match((DETECTION, DETECTION), targets, ignore_class=True) == [0]
    assert match((replace(DETECTION, category="pothole"),), targets) == [0]
    assert box_size(DETECTION.box, 640, 320, 160) == "medium"


def test_track_expires_and_separates_categories():
    tracker = TrackAssociator(missed_samples=1)
    assert tracker.update(0, [DETECTION])[0][:2] == (1, True)
    assert tracker.update(1, [DETECTION])[0][:2] == (1, False)
    assert tracker.update(2, [replace(DETECTION, category="pothole")])[0][:2] == (2, True)
    assert tracker.update(4, [DETECTION])[0][:2] == (3, True)


def test_checkpoint_ids_and_digests(tmp_path):
    weights = tmp_path / "runs" / "sample" / "weights"
    weights.mkdir(parents=True)
    (weights / "best.pt").write_bytes(b"abc")
    (weights / "last.pt").write_bytes(b"other")
    key, = discover(tmp_path)
    first = identify(tmp_path, key)
    (weights / "best.pt").write_bytes(b"different")
    assert first.sha256 != identify(tmp_path, key).sha256
    with pytest.raises(ValueError):
        identify(tmp_path, "../different.pt")
    with pytest.raises(ValueError):
        Options(image_size=65)


def test_batch_discovery_excludes_its_own_outputs(tmp_path):
    store = tmp_path / "private"
    store.mkdir()
    (store / "annotated.png").touch()
    (tmp_path / "input.png").touch()
    assert list(paths([tmp_path], store)) == [tmp_path / "input.png"]
