"""Validated inputs and normalized detection coordinates."""
from dataclasses import dataclass
import math
import re

from data.schema import CLASSES


@dataclass(frozen=True, slots=True)
class Options:
    confidence: float = .25
    iou: float = .7
    image_size: int = 640
    device: str = "cpu"
    stride: int = 1

    def __post_init__(self):
        if not (0 < self.confidence <= 1 and 0 < self.iou <= 1):
            raise ValueError("Confidence and IoU must be in (0, 1].")
        if not 64 <= self.image_size <= 1280 or self.image_size % 32:
            raise ValueError("Image size must be a multiple of 32 from 64 to 1280.")
        if not re.fullmatch(r"cpu|[0-9]+", self.device):
            raise ValueError("Select CPU or a single CUDA device index.")
        if not 1 <= self.stride <= 30:
            raise ValueError("Frame stride must be from 1 to 30.")


@dataclass(frozen=True, slots=True)
class Limits:
    bytes: int = 200 * 1024 * 1024
    pixels: int = 16_000_000
    frames: int = 18_000

    def __post_init__(self):
        if min(self.bytes, self.pixels, self.frames) < 1:
            raise ValueError("Media limits must be positive.")


@dataclass(frozen=True, slots=True)
class Detection:
    category: str
    confidence: float
    box: tuple[float, float, float, float]

    def __post_init__(self):
        x1, y1, x2, y2 = self.box
        if self.category not in CLASSES or not (0 <= self.confidence <= 1):
            raise ValueError("Invalid detection category or score.")
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("Invalid normalized box.")
        if not all(math.isfinite(value) for value in self.box):
            raise ValueError("Box coordinates must be finite.")
