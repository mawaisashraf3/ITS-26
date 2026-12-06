"""Bounded, deterministic same-class IoU association within a video."""
from inspection.geometry import iou


class TrackAssociator:
    def __init__(self, threshold=.35, missed_samples=2):
        self.threshold = threshold
        self.missed_samples = missed_samples
        self.active = {}
        self.next_id = 1

    def update(self, sample, detections):
        self.active = {key: value for key, value in self.active.items()
                       if sample - value[0] <= self.missed_samples + 1}
        matches = []
        for index, item in enumerate(detections):
            for track, (_, previous) in self.active.items():
                if item.category == previous.category:
                    score = iou(item.box, previous.box)
                    if score >= self.threshold:
                        matches.append((-score, track, index))
        assigned, used = {}, set()
        for _, track, index in sorted(matches):
            if index not in assigned and track not in used:
                assigned[index] = track
                used.add(track)
        result = []
        for index, item in enumerate(detections):
            is_new = index not in assigned
            track = assigned.get(index, self.next_id)
            self.next_id += int(is_new)
            self.active[track] = (sample, item)
            result.append((track, is_new, item))
        return result
