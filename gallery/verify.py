"""Check figure integrity, image uniqueness and README publication coverage."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from PIL import Image


def verify(root, readme=None, minimum_model=40):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    figures = manifest["figures"]
    names = {item["file"] for item in figures}
    if len(figures) < 40 or len(figures) != len(names) or manifest["total"] != len(figures):
        raise ValueError("Manifest does not contain at least 40 uniquely named figures.")
    empirical = sum(item.get("model_result") is True for item in figures)
    if manifest["model_results"] != empirical or empirical < minimum_model:
        raise ValueError(f"Expected at least {minimum_model} archived model-result figures.")
    if names != {path.name for path in root.glob("*.png")}:
        raise ValueError("Published PNGs and manifest entries differ.")
    hashes, pixels = set(), set()
    for item in figures:
        path = root / item["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if item["sha256"] != digest or digest in hashes:
            raise ValueError(f"Missing or duplicated image bytes: {path}")
        if not item["caption"] or not item["evidence"]:
            raise ValueError(f"Missing caption or evidence: {path}")
        hashes.add(digest)
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            digest = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        if digest in pixels:
            raise ValueError(f"Duplicate rendered pixels: {path}")
        pixels.add(digest)
    if readme:
        prefix = root.resolve().relative_to(readme.resolve().parent).as_posix()
        text = readme.read_text(encoding="utf-8")
        markdown = re.findall(r"!\[[^\]]*\]\(" + re.escape(prefix) + r"/([^\s)]+)\)", text)
        if len(markdown) != len(figures) or set(markdown) != names:
            raise ValueError("The repository README must embed each figure once.")
    return len(figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("--readme", type=Path)
    parser.add_argument("--minimum-model", type=int, default=40)
    args = parser.parse_args()
    print(f"Verified {verify(args.gallery, args.readme, args.minimum_model)} distinct, captioned PNG figures.")


if __name__ == "__main__":
    main()
