"""COCO-style AP for small boxes in original image pixels."""
from collections import defaultdict
import math

import numpy as np

from data.schema import CLASSES
from inspection.geometry import iou

THRESHOLDS = np.linspace(.50, .95, 10)
SMALL_MAX = 32 ** 2


def area(box, width, height):
    return (box[2] - box[0]) * width * (box[3] - box[1]) * height


def interpolate(ranked, count):
    if not ranked:
        return 0.
    labels = np.asarray([matched for _, matched in sorted(ranked, key=lambda item: -item[0])])
    recall = labels.cumsum() / count
    precision = labels.cumsum() / np.arange(1, len(labels)+1)
    upper = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0., 1., 101), side="left")
    valid = indices < len(upper)
    result = np.zeros(101)
    result[valid] = upper[indices[valid]]
    return float(result.mean())


def match_image(detections, targets, threshold, width, height):
    """Prefer in-range targets, and suppress ignored-area matches from the score list."""
    available = list(enumerate(targets))
    for detection in sorted(detections, key=lambda item: -item.confidence)[:100]:
        choices = []
        for index, (bounds, ignored) in available:
            score = iou(detection.box, bounds)
            if score >= threshold:
                choices.append((not ignored, score, -index))
        if choices:
            in_range, _, negative = max(choices)
            available = [item for item in available if item[0] != -negative]
            if in_range:
                yield detection.confidence, 1
        elif area(detection.box, width, height) < SMALL_MAX:
            yield detection.confidence, 0


def small_ap(cases):
    """Cases are (width, height, targets by class, post-NMS detections)."""
    count = defaultdict(int)
    findings = defaultdict(list)
    for width, height, targets, detections in cases:
        for category in CLASSES:
            labeled = [(bounds, area(bounds, width, height) >= SMALL_MAX) for name, bounds, _ in targets if name == category]
            eligible = [item for item in detections if item.category == category]
            count[category] += sum(not ignore for _, ignore in labeled)
            for index, cutoff in enumerate(THRESHOLDS):
                findings[category, index].extend(match_image(eligible, labeled, cutoff, width, height))
    per_class = {
        name: (float(np.mean([interpolate(findings[name, index], count[name]) for index in range(len(THRESHOLDS))]))
               if count[name] else None)
        for name in CLASSES
    }
    valid = [value for value in per_class.values() if value is not None]
    return {"ap50_95": float(np.mean(valid)) if valid else None, "box_area_upper_exclusive_px2": SMALL_MAX,
            "image_space": "original", "candidate_limit_per_image_class": 100,
            "recall_points": 101, "support_by_class": dict(count), "per_class": per_class}


def predict_cases(model, samples, *, device, imgsz):
    """Reuse the evaluated checkpoint and read the already-selected test image list."""
    from PIL import Image
    from pathlib import Path
    from ultralytics.data.utils import img2label_paths

    from inspection.domain import Detection

    labels = img2label_paths([str(sample) for sample in samples])
    for path, label in zip(samples, labels):
        with Image.open(path) as image:
            width, height = image.size
        targets = []
        for line in Path(label).read_text(encoding="utf-8").splitlines():
            if line.strip():
                tag, x, y, w, h = line.split()
                x, y, w, h = map(float, (x, y, w, h))
                targets.append((CLASSES[int(tag)], (x-w/2, y-h/2, x+w/2, y+h/2), None))
        result = model.predict(str(path), device=device, imgsz=imgsz, conf=.001, iou=.7,
                               max_det=300, verbose=False)[0]
        detections = []
        for label_id, score, box in zip(result.boxes.cls.int().cpu().tolist(),
                                        result.boxes.conf.cpu().tolist(),
                                        result.boxes.xyxyn.clamp(0, 1).cpu().tolist()):
            if all(math.isfinite(value) for value in box) and box[0] < box[2] and box[1] < box[3]:
                detections.append(Detection(CLASSES[label_id], score, tuple(box)))
        yield width, height, targets, detections
