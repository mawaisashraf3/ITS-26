"""Read annotated held-out images for operating-point diagnostics."""
from pathlib import Path

from PIL import Image
import yaml

from data.schema import CLASSES


def box_size(box, width, height, image_size):
    x1, y1, x2, y2 = box
    scale = min(image_size / width, image_size / height)
    area = (x2 - x1) * width * (y2 - y1) * height * scale ** 2
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"


def samples(config_path, split, image_size):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = (config_path.parent / config.get("path", ".")).resolve()
    listing = root / config[split]
    for name in listing.read_text(encoding="utf-8").splitlines():
        if not name.strip():
            continue
        path = (listing.parent / name).resolve(strict=True)
        parts = list(path.parts)
        index = len(parts) - 1 - parts[::-1].index("images")
        parts[index] = "labels"
        label = Path(*parts).with_suffix(".txt")
        with Image.open(path) as image:
            width, height = image.size
        targets = []
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            category, x, y, w, h = line.split()
            x, y, w, h = (float(n) for n in (x, y, w, h))
            box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            targets.append((CLASSES[int(category)], box, box_size(box, width, height, image_size)))
        yield path, targets
