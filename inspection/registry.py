"""Discover trusted local checkpoints and identify their exact bytes."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Checkpoint:
    key: str
    path: Path
    sha256: str
    variant: str


def discover(results):
    results = results.resolve()
    for folder, pattern in (("runs", "best.pt"), ("weights", "*.pt")):
        for candidate in sorted((results / folder).rglob(pattern)):
            if "upstream" in candidate.relative_to(results).parts[:-1]:
                continue
            target = candidate.resolve()
            if target.is_file() and target.is_relative_to(results / folder):
                yield candidate.relative_to(results).as_posix()


def identify(results, key):
    if key not in set(discover(results)):
        raise ValueError("Unknown checkpoint. Select a file registered under results/runs or results/weights.")
    path = (results / key).resolve()
    variant = path.stem
    provenance = path.parent.parent / "provenance.json"
    if key.startswith("runs/") and provenance.is_file():
        try:
            variant = json.loads(provenance.read_text(encoding="utf-8")).get("variant") or variant
        except (ValueError, AttributeError, OSError):
            pass
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return Checkpoint(key, path, digest, variant)
