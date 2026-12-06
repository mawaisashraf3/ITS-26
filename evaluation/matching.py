"""Class-aware fixed-threshold matching in descending score order."""
from inspection.geometry import iou


def match(detections, targets, *, threshold=.5, ignore_class=False):
    remaining = set(range(len(targets)))
    hits = []
    for detection in sorted(detections, key=lambda item: -item.confidence):
        candidates = [(iou(detection.box, targets[index][1]), -index) for index in remaining
                      if ignore_class or targets[index][0] == detection.category]
        if candidates:
            score, negative = max(candidates)
            if score >= threshold:
                remaining.remove(-negative)
                hits.append(-negative)
    return hits
