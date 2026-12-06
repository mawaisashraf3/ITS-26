"""Detect exact and perceptual overlap before generating any training views."""
from collections import defaultdict
from hashlib import sha256

from PIL import Image


def fingerprint(path):
    with Image.open(path) as image:
        pixels = image.convert("RGB")
        decoded = sha256(f"{image.size}:".encode() + pixels.tobytes()).hexdigest()
        thumbnail = pixels.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        values = list(thumbnail.getdata())
        bits = 0
        for row in range(8):
            for col in range(8):
                idx = row * 9 + col
                bits = (bits << 1) | (values[idx] > values[idx + 1])
        return image.size, decoded, bits


class Groups:
    def __init__(self, count):
        self.parents = list(range(count))

    def root(self, index):
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def join(self, first, second):
        a, b = sorted((self.root(first), self.root(second)))
        self.parents[b] = a


def find_overlaps(records, radius, groups):
    """Use disjoint bit bands to enumerate all candidates within the Hamming radius."""
    buckets = defaultdict(list)
    first_hash = {}
    groups_by_name = {}
    edges = []
    for index, record in enumerate(records):
        digest, bits, name = (record[key] for key in ("sha256_rgb", "dhash", "capture"))
        if name:
            groups.join(index, groups_by_name.setdefault(name, index))
        first = first_hash.setdefault(digest, index)
        if first != index:
            groups.join(first, index)
            edges.append((first, index, "exact", 0))
            continue
        candidates = set()
        for band in range(radius + 1):
            start = band * 64 // (radius + 1)
            end = (band + 1) * 64 // (radius + 1)
            key = band, (bits >> start) & ((1 << (end - start)) - 1)
            candidates.update(buckets[key])
            buckets[key].append(index)
        for previous in sorted(candidates):
            distance = (records[previous]["dhash"] ^ bits).bit_count()
            if distance <= radius:
                groups.join(previous, index)
                edges.append((previous, index, "perceptual", distance))
    return edges
