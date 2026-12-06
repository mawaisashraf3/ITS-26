"""Replay exact local checkpoints and retain actual scores and normalized boxes."""
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from inspection.detector import detect
from inspection.domain import Options
from inspection.frames import load_image
from inspection.geometry import iou

FLOOR = .0001
IOU = .5


@dataclass
class Replay:
    checkpoint: object
    targets: dict
    predictions: dict

    def support(self, category=None):
        return sum(tag == category or category is None for rows in self.targets.values() for tag, _, _ in rows)


def replay(checkpoint, targets, *, image_size=160):
    predictions = {}
    options = Options(confidence=FLOOR, image_size=image_size)
    for path in targets:
        frame = load_image(path, 30_000_000)
        predictions[path] = detect(checkpoint, frame, options)
    return Replay(checkpoint, targets, predictions)


def paired(replay, *, cutoff=FLOOR, category=None, threshold=IOU, agnostic=False):
    """Return per-detection assignments in global descending score order."""
    rank = sorted(((-det.confidence, path, index, det)
                   for path, detections in replay.predictions.items()
                   for index, det in enumerate(detections) if det.confidence >= cutoff
                   and (category is None or det.category == category)), key=lambda row: row[:3])
    remaining = {path: set(range(len(targets))) for path, targets in replay.targets.items()}
    for _, path, _, det in rank:
        targets = replay.targets[path]
        choices = [(iou(det.box, targets[index][1]), -index) for index in remaining[path]
                   if agnostic or targets[index][0] == det.category]
        overlap, negative = max(choices, default=(0, 0))
        assignment = -negative if overlap >= threshold else None
        if assignment is not None:
            remaining[path].remove(assignment)
        yield path, det, assignment, overlap


def curve(replay, *, category=None):
    support = replay.support(category)
    rows = []
    n, true = 0, 0
    for score, group in groupby(paired(replay, category=category), key=lambda row: row[1].confidence):
        for _, _, index, _ in group:
            n += 1
            true += index is not None
        rows.append((score, true / n, true / support if support else np.nan))
    return np.asarray(rows, dtype=float).reshape(-1, 3)


def best_overlaps(replay, *, cutoff=FLOOR, agnostic=True):
    return [max((iou(det.box, box) for det in replay.predictions[path]
                 if det.confidence >= cutoff and (agnostic or det.category == category)), default=0)
            for path, targets in replay.targets.items() for category, box, _ in targets]
