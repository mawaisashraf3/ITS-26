"""Orchestrate one isolated inspection and publish only complete artifacts."""
from dataclasses import asdict
from itertools import chain
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
from uuid import uuid4

from inspection.database import now
from inspection.detector import detect
from inspection.domain import Limits
from inspection.encoding import mp4, png
from inspection.frames import load_image, video_frames
from inspection.inputs import media_kind, spool
from inspection.observations import Observations
from inspection.render import render
from inspection.tracking import TrackAssociator


def inspect(db, stream, name, route, checkpoint, options, *, limits=Limits(), predict=detect):
    route = route.strip()
    if not route or len(route) > 160:
        raise ValueError("Enter a route or site identifier of 1 to 160 characters.")
    kind, suffix = media_kind(name)
    started = perf_counter()
    key = uuid4().hex
    artifacts = db.root / "artifacts"
    artifacts.mkdir(exist_ok=True)
    final = artifacts / key
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=db.root) as temp:
        stage = Path(temp)
        source = stage / f"input{suffix}"
        digest, size = spool(stream, source, limits.bytes)
        public = stage / "output"
        public.mkdir()
        media = "annotated.png" if kind == "image" else "annotated.mp4"
        tracker = TrackAssociator()
        with (public / "observations.csv").open("w", encoding="utf-8", newline="") as csv_file:
            observations = Observations(csv_file)
            if kind == "image":
                frame = load_image(source, limits.pixels)
                items = tracker.update(0, predict(checkpoint, frame, options))
                observations.write(0, 0, items)
                png(public / media, render(frame, items))
            else:
                with video_frames(source, limits, options.stride) as (fps, frames):
                    first = next(frames, None)
                    if first is None:
                        raise ValueError("No video frames could be decoded.")
                    with mp4(public / media, fps / options.stride, first[2]) as append:
                        for sample, (index, seconds, frame) in enumerate(chain((first,), frames)):
                            items = tracker.update(sample, predict(checkpoint, frame, options))
                            observations.write(index, seconds, items)
                            append(render(frame, items))
        payload = {
            "schema_version": 1, "id": key, "created": now(), "route": route, "kind": kind,
            "source_name": Path(name.replace("\\", "/")).name, "source_sha256": digest, "source_bytes": size,
            "checkpoint": checkpoint.key, "checkpoint_sha256": checkpoint.sha256, "variant": checkpoint.variant,
            "settings": asdict(options), "processed_frames": observations.frames,
            "observations": dict(observations.counts), "tracks": dict(observations.tracks),
            "media": media, "processing_seconds": round(perf_counter() - started, 3),
        }
        public.rename(final)
        try:
            db.insert(payload)
        except Exception:
            shutil.rmtree(final)
            raise
    return db.get(key)
