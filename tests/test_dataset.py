import json
import random

from PIL import Image
import pytest

from data.audit import Groups, find_overlaps
from data.prepare import prepare, voc_labels
from data.schema import MAPPINGS, RDD


def make_source(raw, count=36):
    raw.mkdir()
    for i in range(count):
        rand = random.Random(i)
        pixels = rand.randbytes(64 * 64 * 3)
        Image.frombytes("RGB", (64, 64), pixels).save(raw / f"{i:04}.png")
        code = ("D00", "D10", "D20", "D40")[i % 4]
        (raw / f"{i:04}.xml").write_text(
            f"<annotation><size><width>64</width><height>64</height></size>"
            f"<object><name>{code}</name><bndbox><xmin>4</xmin><ymin>8</ymin>"
            f"<xmax>36</xmax><ymax>24</ymax></bndbox></object></annotation>")
    return raw


def test_voc(tmp_path):
    source = make_source(tmp_path / "source", 1)
    rows, ignored = voc_labels(source / "0000.xml", (64, 64), RDD)
    assert rows == [(0, .3125, .25, .5, .25)]
    assert ignored == {}
    xml = source / "0000.xml"
    xml.write_text(xml.read_text().replace("D00", "Longitudinal crack"))
    assert voc_labels(xml, (64, 64), MAPPINGS["uav-pdd2023"]) == (rows, {})
    with pytest.raises(ValueError, match="disagrees"):
        voc_labels(source / "0000.xml", (63, 64), RDD)


def test_overlaps():
    records = [
        dict(sha256_rgb="a", dhash=0b0000, capture=""),
        dict(sha256_rgb="b", dhash=0b0011, capture="road-7"),
        dict(sha256_rgb="a", dhash=0b0000, capture=""),
        dict(sha256_rgb="c", dhash=2**64-1, capture="road-7"),
    ]
    groups = Groups(4)
    links = find_overlaps(records, radius=2, groups=groups)
    assert links == [(0, 1, "perceptual", 2), (0, 2, "exact", 0)]
    assert {groups.root(index) for index in range(4)} == {0}


def test_preparation_is_reproducible(tmp_path):
    source = make_source(tmp_path / "source")
    destination = tmp_path / "prepared"
    with pytest.raises(ValueError, match="capture groups"):
        prepare({"rdd2022": source}, destination)
    prepare({"rdd2022": source}, destination, allow_provisional=True, balance=3)
    other = tmp_path / "another"
    prepare({"rdd2022": source}, other, allow_provisional=True, balance=3)
    assert (destination / "audit.json").read_bytes() == (other / "audit.json").read_bytes()
    assert len(list(source.glob("*.xml"))) == 36
    for split in ("val", "test"):
        assert (destination / f"rdd2022-{split}.txt").read_bytes() == (
            destination / f"rdd2022-balanced-{split}.txt").read_bytes()
    with pytest.raises(FileExistsError):
        prepare({"rdd2022": source}, destination, allow_provisional=True)



def test_shared_images_never_cross_release_splits(tmp_path):
    first = make_source(tmp_path / "first")
    second = make_source(tmp_path / "second")
    destination = tmp_path / "prepared"
    prepare({"rdd2022": first, "rdd2020": second}, destination, allow_provisional=True)
    records = json.loads((destination / "audit.json").read_text())["records"]
    pairs = zip(records[:36], records[36:])
    assert all(a["sha256_rgb"] == b["sha256_rgb"] and a["split"] == b["split"]
               for a, b in pairs)
    for split in ("train", "val", "test"):
        pooled = (destination / f"pooled-{split}.txt").read_text().splitlines()
        individual = (destination / f"rdd2022-{split}.txt").read_text().splitlines()
        assert len(pooled) == len(individual)


def test_prepared_verifier_detects_label_changes(tmp_path):
    from data.verify_prepared import verify

    source = make_source(tmp_path / "source")
    destination = tmp_path / "prepared"
    prepare({"rdd2022": source}, destination, allow_provisional=True)
    yaml_path = destination / "rdd2022.yaml"
    assert verify(yaml_path, pixels=True)["test"]["images"] > 0
    label = next((destination / "labels" / "test").glob("*.txt"))
    label.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the audit"):
        verify(yaml_path)
