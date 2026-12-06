"""Stream observation rows while accumulating bounded inspection summaries."""
from collections import Counter
import csv


class Observations:
    columns = ("frame", "seconds", "track_id", "category", "confidence", "x1", "y1", "x2", "y2")

    def __init__(self, file):
        self.writer = csv.writer(file)
        self.writer.writerow(self.columns)
        self.frames = 0
        self.counts = Counter()
        self.tracks = Counter()

    def write(self, frame, seconds, items):
        self.frames += 1
        for track, is_new, detection in items:
            self.counts[detection.category] += 1
            if is_new:
                self.tracks[detection.category] += 1
            self.writer.writerow((frame, f"{seconds:.6f}", track, detection.category,
                                  f"{detection.confidence:.7f}", *(f"{x:.7f}" for x in detection.box)))
