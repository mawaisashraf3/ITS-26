"""Verify prepared view membership, annotation text and optionally decoded image hashes."""
import argparse
import json
from pathlib import Path
import re

import yaml

from data.audit import fingerprint
from data.schema import source_membership

SPLITS = ("train", "val", "test")
STEM = re.compile(r"(?P<index>[0-9]{7,})(?:-repeat(?P<repeat>[1-9][0-9]*))?")


def verify_split(root, rows, view, split, images, *, pixels=False):
    """Validate against source membership before applying any evaluation-only filtering."""
    root = root.resolve()
    view_source = view.removesuffix("-balanced")
    expected, hashes = set(), set()
    for index, row in enumerate(rows):
        digest = row["sha256_rgb"]
        if (row["split"] == split and not row["excluded"] and digest not in hashes
                and source_membership(row["source"], view_source)):
            expected.add(index)
            hashes.add(digest)
    seen_paths, originals = set(), set()
    for image in images:
        parsed = STEM.fullmatch(image.stem)
        if image.parent != root / "images" / split or parsed is None or image in seen_paths:
            raise ValueError(f"Invalid or repeated {split} list entry: {image}")
        index = int(parsed["index"])
        repeated = parsed["repeat"] is not None
        if index not in expected or (repeated and (split != "train" or not view.endswith("-balanced"))):
            raise ValueError(f"{image.name} is outside its audited {view}/{split} membership.")
        if not repeated:
            originals.add(index)
        seen_paths.add(image)
        row = rows[index]
        if not image.is_file() or image.suffix.lower() != Path(row["image"]).suffix.lower():
            raise ValueError(f"Prepared image missing or has an unexpected extension: {image}")
        label = root / "labels" / split / image.with_suffix(".txt").name
        expected_text = "".join(f"{cls} {x:.9f} {y:.9f} {w:.9f} {h:.9f}\n"
                                for cls, x, y, w, h in row["labels"])
        if label.read_text(encoding="utf-8") != expected_text:
            raise ValueError(f"Prepared annotation differs from the audit: {label}")
        if pixels and fingerprint(image)[1] != row["sha256_rgb"]:
            raise ValueError(f"Decoded pixels differ from the audit: {image}")
    if expected != originals:
        raise ValueError(f"{view}/{split} is missing {len(expected - originals)} audited original images.")
    return {"images": len(seen_paths), "originals": len(originals), "repeat_entries": len(seen_paths) - len(originals)}


def verify(data, *, pixels=False):
    data = data.resolve(strict=True)
    root = data.parent
    rows = json.loads((root / "audit.json").read_text(encoding="utf-8"))["records"]
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    result = {}
    for split in SPLITS:
        listing = root / config[split]
        paths = [(listing.parent / line).resolve() for line in listing.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        result[split] = verify_split(root, rows, data.stem, split, paths, pixels=pixels)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pixels", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.data, pixels=args.pixels), indent=2))


if __name__ == "__main__":
    main()
