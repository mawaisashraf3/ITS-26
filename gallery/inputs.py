"""Load completed measurements and the original held-out image inventory."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import pandas as pd

from evaluation.diagnostic_data import samples
from inspection.registry import Checkpoint

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Run:
    name: str
    logs: Path
    evidence: str
    provenance: dict
    table: pd.DataFrame


def load_runs(archive, fresh=None):
    roots = [(archive / "training", "")] + ([(fresh / "runs", "320-")] if fresh else [])
    result = {}
    for root, prefix in roots:
        for directory in sorted(root.iterdir()):
            table_path = directory / "results.csv"
            provenance_path = directory / "provenance.json"
            if not table_path.is_file() or not provenance_path.is_file():
                continue
            table = pd.read_csv(table_path)
            table.columns = table.columns.str.strip()
            provenance = read_json(provenance_path)
            if "epoch" not in table or len(table) != provenance["epochs"]:
                raise ValueError(f"Incomplete training job: {directory.name}")
            name = prefix + directory.name
            published = "results/gallery-320" if prefix else "results/pilot"
            result[name] = Run(name, directory, f"{published}/training/{directory.name}/results.csv", provenance, table)
    return result


def reports(root, fresh=None):
    roots = [(root, "")] + ([(fresh / "reports", "320-")] if fresh else [])
    output = {}
    for folder, prefix in roots:
        for path in sorted(folder.glob("*/metrics.json")):
            output[prefix + path.parent.name] = read_json(path)
    return output


def checkpoint(root, name):
    path = (root / name / "weights" / "best.pt").resolve(strict=True)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return Checkpoint(name, path, digest, name)


def heldout(prepared, dataset):
    return dict(samples(prepared / f"{dataset}.yaml", "test", 160))
