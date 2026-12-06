"""Project labeled box areas under candidate letterbox resolutions without training."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evaluation.diagnostic_data import samples


def profile(data, resolutions):
    if not resolutions or any(size < 32 for size in resolutions):
        raise ValueError("Supply positive image sizes of at least 32 pixels.")
    rows = []
    for size in sorted(set(resolutions)):
        for split in ("train", "val", "test"):
            inventory = list(samples(data, split, size))
            sizes = Counter(target[2] for _, targets in inventory for target in targets)
            rows.append({"split": split, "image_size": size, "images": len(inventory),
                         "boxes": sum(sizes.values()),
                         **{key: sizes[key] for key in ("small", "medium", "large")}})
    return {"dataset": data.stem, "method": "area after aspect-preserving scaling, before augmentation",
            "area_cutoffs_px2": [32 ** 2, 96 ** 2], "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[160, 320, 640])
    args = parser.parse_args()
    record = profile(args.data.resolve(strict=True), args.sizes)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
