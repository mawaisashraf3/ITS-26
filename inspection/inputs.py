"""Validate and spool an upload without using its client-supplied path."""
import hashlib
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}


def media_kind(name):
    suffix = Path(name).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image", suffix
    if suffix in VIDEO_SUFFIXES:
        return "video", suffix
    raise ValueError("Unsupported media extension.")


def spool(stream, target, max_bytes):
    digest, size = hashlib.sha256(), 0
    with target.open("xb") as output:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                raise ValueError("Upload exceeds the configured byte limit.")
            digest.update(chunk)
            output.write(chunk)
    if size == 0:
        raise ValueError("Empty media input.")
    return digest.hexdigest(), size
