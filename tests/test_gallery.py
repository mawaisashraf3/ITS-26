from pathlib import Path

import pytest

from gallery.archive import Archive, markdown
from gallery.build import embed
from gallery.replay import Replay, curve, paired
from gallery.style import figure
from inspection.domain import Detection


def test_replay_score_ties_and_backgrounds():
    target = Path("annotated")
    background = Path("background")
    hit = Detection("pothole", .4, (.1, .1, .4, .4))
    wrong = Detection("longitudinal_crack", .4, hit.box)
    replay = Replay(None, {target: [("pothole", hit.box, "small")], background: []},
                    {target: [wrong, hit], background: [hit]})
    assert [row[2] for row in paired(replay)] == [None, 0, None]
    assert curve(replay).tolist() == [[.4, 1/3, 1.0]]


def test_archive_guards_minimum_count_and_updates_readme(tmp_path):
    archive = Archive(tmp_path)
    fig, _ = figure("Example", "Test fixture")
    archive.save(fig, "example", "Training", "An example", "Evidence caption.", "unit test")
    with pytest.raises(ValueError, match="at least 40"):
        archive.complete()
    record = archive.complete(minimum=1)
    readme = tmp_path / "project.md"
    readme.write_text("# Project\n")
    embed(readme, record, "gallery/")
    embed(readme, record, "gallery/")
    content = readme.read_text(encoding="utf-8")
    assert content.count("gallery/01-example.png") == 1
    assert "<details>" in content
    assert "Evidence caption." in markdown(record, prefix="")
