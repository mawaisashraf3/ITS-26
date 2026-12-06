"""Replay checkpoints at multiple confidence cutoffs and audit localization and size recall."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2

from evaluation.diagnostic_data import samples
from evaluation.matching import match
from inspection.detector import detect
from inspection.domain import Options
from inspection.registry import Checkpoint


def diagnose(checkpoint, data, *, image_size=160, device="cpu", split="test",
             thresholds=(.0001, .001, .01, .05, .25)):
    thresholds = tuple(sorted(set(thresholds)))
    if not thresholds or not all(0 < x <= 1 for x in thresholds):
        raise ValueError("Supply positive confidence thresholds up to 1.")
    options = Options(thresholds[0], .7, image_size, device)
    support, by_class = Counter(), Counter()
    rows = {threshold: Counter() for threshold in thresholds}
    size_hits = {threshold: Counter() for threshold in thresholds}
    image_count = 0
    for path, targets in samples(data, split, image_size):
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot decode {path}")
        predictions = detect(checkpoint, frame, options)
        image_count += 1
        support.update(target[2] for target in targets)
        by_class.update(target[0] for target in targets)
        for cutoff, row in rows.items():
            keep = [item for item in predictions if item.confidence >= cutoff]
            hits = match(keep, targets)
            row.update(predictions=len(keep), true_positives=len(hits),
                       agnostic_matches=len(match(keep, targets, ignore_class=True)),
                       loose_agnostic_matches=len(match(keep, targets, ignore_class=True, threshold=.25)))
            size_hits[cutoff].update(targets[index][2] for index in hits)
    if not image_count:
        raise ValueError("Selected split is empty.")
    return {"checkpoint": checkpoint.key, "weights_sha256": checkpoint.sha256,
            "dataset": data.stem, "split": split, "image_size": image_size,
            "nms_iou": .7, "match_iou": .5, "images": image_count,
            "support_by_class": dict(by_class), "support_by_size": dict(support),
            "settings": {"single_image_inference": True, "prediction_floor": thresholds[0]},
            "operating_points": [
                {"confidence": cutoff, **row,
                 "precision": row["true_positives"] / row["predictions"] if row["predictions"] else None,
                 "recall": row["true_positives"] / support.total() if support else None,
                 "recall_by_size": {size: size_hits[cutoff][size] / count for size, count in support.items()}}
                for cutoff, row in rows.items()]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", required=True, type=Path)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--image-size", default=160, type=int)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--split", choices=("val", "test"), default="test")
    args = cli.parse_args()
    with args.weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    checkpoint = Checkpoint(args.weights.parent.parent.name, args.weights.resolve(), digest, "diagnostic")
    report = diagnose(checkpoint, args.data.resolve(), image_size=args.image_size,
                      device=args.device, split=args.split)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
