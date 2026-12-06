"""Run local inspection batches, inspect the queue, review and export bundles."""
import argparse
import json
import os
from pathlib import Path
import sys
import sqlite3

import cv2

from inspection.database import Database, STATES
from inspection.domain import Options
from inspection.inputs import IMAGE_SUFFIXES, VIDEO_SUFFIXES
from inspection.registry import discover, identify
from inspection.reporting import write_bundle
from inspection.service import inspect


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", type=Path, default=Path(os.getenv("ITS26_INSPECTIONS", ".inspections")))
    cli.add_argument("--results", type=Path, default=Path(os.getenv("ITS26_RESULTS", "results")))
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("models")
    batch = commands.add_parser("run")
    batch.add_argument("inputs", type=Path, nargs="+")
    batch.add_argument("--checkpoint", required=True)
    batch.add_argument("--route", required=True)
    batch.add_argument("--confidence", type=float, default=.25)
    batch.add_argument("--iou", type=float, default=.7)
    batch.add_argument("--image-size", type=int, default=640)
    batch.add_argument("--device", default="cpu")
    batch.add_argument("--stride", type=int, default=1)
    queue = commands.add_parser("queue")
    queue.add_argument("--status", choices=STATES)
    queue.add_argument("--route")
    queue.add_argument("--limit", type=int, default=100)
    queue.add_argument("--offset", type=int, default=0)
    view = commands.add_parser("show")
    view.add_argument("id")
    review = commands.add_parser("review")
    review.add_argument("id")
    review.add_argument("--revision", required=True, type=int)
    review.add_argument("--status", required=True, choices=STATES)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--note", required=True)
    export = commands.add_parser("export")
    export.add_argument("id")
    export.add_argument("output", type=Path)
    return cli


def paths(inputs, store):
    for path in inputs:
        if path.is_dir():
            yield from (entry for entry in sorted(path.rglob("*"))
                        if entry.is_file() and not entry.resolve().is_relative_to(store)
                        and entry.suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES)
        else:
            yield path


def dispatch(args):
    if args.command == "models":
        return list(discover(args.results)), 0
    db = Database(args.store)
    if args.command == "queue":
        return db.queue(status=args.status, route=args.route, limit=args.limit, offset=args.offset), 0
    if args.command == "show":
        return db.get(args.id), 0
    if args.command == "review":
        db.review(args.id, args.revision, args.status, args.reviewer, args.note)
        return db.get(args.id), 0
    if args.command == "export":
        created = False
        try:
            with args.output.open("xb") as stream:
                created = True
                write_bundle(db, args.id, stream)
        except Exception:
            if created:
                args.output.unlink()
            raise
        return {"file": str(args.output)}, 0

    options = Options(args.confidence, args.iou, args.image_size, args.device, args.stride)
    checkpoint = identify(args.results, args.checkpoint)
    completed, errors, seen = [], [], set()
    for path in paths(args.inputs, db.root):
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            with path.open("rb") as stream:
                result = inspect(db, stream, path.name, args.route, checkpoint, options)
            completed.append({"input": str(path), "id": result["id"], "observations": result["observations"]})
        except (ValueError, OSError, RuntimeError, cv2.error) as exc:
            errors.append({"input": str(path), "error": str(exc)})
    if not seen:
        errors.append({"error": "No supported media files found."})
    return {"completed": completed, "errors": errors}, int(bool(errors))


def main():
    args = parser().parse_args()
    try:
        payload, code = dispatch(args)
    except (ValueError, OSError, RuntimeError, KeyError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
