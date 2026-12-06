"""Evaluate trusted road-damage checkpoints and export machine-readable results."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.utils import img2label_paths
from ultralytics.utils.checks import check_imgsz
import yaml

from data.schema import CLASSES, source_membership
from data.verify_prepared import verify_split
from evaluation.area_ap import predict_cases, small_ap as calculate_small_ap
from ultralytics.utils.torch_utils import get_flops
from models.network import RoadModel  # Checkpoints refer to this importable class.


class NoIndependentSamples(ValueError):
    """All target samples were present in source capture or overlap groups."""


def evaluate(weights, data, output, *, device="cpu", imgsz=640, batch=8, split="test",
             benchmark_frames=30, exclude_source=None, small_ap=False):
    weights, data, output = (Path(path).resolve() for path in (weights, data, output))
    if output.exists():
        raise FileExistsError(output)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    model = YOLO(str(weights), task="detect")
    if tuple(model.names.values()) != CLASSES:
        raise ValueError(f"{weights} does not use the project class taxonomy")
    run = weights.parent.parent
    provenance_file = run / "provenance.json"
    provenance = json.loads(provenance_file.read_text(encoding="utf-8")) if provenance_file.exists() else {}
    initialization = None
    runtime = run / "training_runtime.jsonl"
    if runtime.is_file():
        status = json.loads(runtime.read_text(encoding="utf-8").splitlines()[0])
        initialization = (status.get("initialization") or {}).get("sha256")
    audit = data.parent / "audit.json"
    audit_hash = hashlib.sha256(audit.read_bytes()).hexdigest() if audit.exists() else None
    same_audit = audit_hash is not None and provenance.get("inputs_sha256", {}).get("audit.json") == audit_hash
    listing = data.parent / config[split]
    samples = [(listing.parent / line).resolve() for line in listing.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    initial_samples = len(samples)
    rows = None
    if same_audit:
        rows = json.loads(audit.read_text(encoding="utf-8"))["records"]
        verify_split(data.parent, rows, data.stem, split, samples)
    if exclude_source:
        if not same_audit:
            raise ValueError("Transfer filtering requires the same audited source inventory used for fitting")
        source_groups = {row["group"] for row in rows if source_membership(row["source"], exclude_source)}
        if not source_groups:
            raise ValueError(f"{exclude_source} is absent from {audit}")
        if provenance["dataset"].removesuffix("-balanced") != exclude_source:
            raise ValueError("Transfer filter must identify the checkpoint training source")
        samples = [sample for sample in samples if rows[int(sample.stem)]["group"] not in source_groups]
    if not samples:
        if exclude_source and initial_samples:
            raise NoIndependentSamples(f"Every {data.stem} {split} group is present in {exclude_source}")
        raise ValueError(f"No images in {listing}")
    device_label = platform.processor() or platform.machine()
    if device != "cpu" and torch.cuda.is_available():
        device_label = torch.cuda.get_device_name(int(device.removeprefix("cuda:").split(",")[0]))
    with tempfile.TemporaryDirectory() as temp:
        evaluation_yaml = data
        if exclude_source:
            listing = Path(temp) / "transfer.txt"
            listing.write_text("".join(f"{sample}\n" for sample in samples), encoding="utf-8")
            evaluation_yaml = Path(temp) / f"{data.stem}.yaml"
            filtered = {**config, "path": str(data.parent), split: str(listing)}
            evaluation_yaml.write_text(yaml.safe_dump(filtered), encoding="utf-8")
        result = model.val(data=str(evaluation_yaml), split=split, batch=batch, imgsz=imgsz,
                           device=device, plots=True, project=str(output.parent), name=output.name,
                           exist_ok=True, workers=0, conf=.001, iou=.7)
    box = result.box
    support = Counter()
    for path in img2label_paths([str(item) for item in samples]):
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                support[int(line.split()[0])] += 1
    aps = {name: None if not support[index] else {"ap50": 0.0, "ap50_95": 0.0}
           for index, name in enumerate(CLASSES)}
    for index, row in zip(box.ap_class_index, box.all_ap):
        aps[CLASSES[index]] = {"ap50": float(row[0]), "ap50_95": float(row.mean())}
    times = []
    if benchmark_frames:
        count = min(benchmark_frames, len(samples))
        chosen = [samples[index] for index in np.linspace(0, len(samples) - 1, count, dtype=int)]
        for _ in range(3):
            model.predict(str(chosen[0]), imgsz=imgsz, device=device, conf=.25, iou=.7, verbose=False)
        for sample in chosen:
            tick = time.perf_counter()
            model.predict(str(sample), imgsz=imgsz, device=device, conf=.25, iou=.7, verbose=False)
            times.append(1000 * (time.perf_counter() - tick))
    latency = float(np.mean(times)) if times else None
    actual_size = int(check_imgsz(imgsz, stride=int(model.model.stride.max()), max_dim=1))
    estimate = get_flops(model.model, imgsz=actual_size)
    small = calculate_small_ap(predict_cases(model, samples, device=device, imgsz=actual_size)) if small_ap else None
    report = {
        "variant": provenance.get("variant", "unknown"), "training_dataset": provenance.get("dataset", "unknown"),
        "evaluation_dataset": data.stem, "split": split, "images": len(samples),
        "transfer_excluded_source": exclude_source, "transfer_removed_images": initial_samples - len(samples),
        "shared_train_eval_audit": same_audit,
        "split_protocol": provenance.get("split_protocol", "unknown") if same_audit else "unverified",
        "audit_sha256": audit_hash, "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "seed": provenance.get("seed"), "epochs": provenance.get("epochs"),
        "training_settings_sha256": provenance.get("training_settings_sha256"),
        "training_imgsz": provenance.get("training_imgsz"),
        "training_batch": provenance.get("training_batch"),
        "torch": torch.__version__,
        "device": device_label, "device_arg": device, "batch": batch,
        "imgsz": actual_size,
        "gflops": float(estimate) if estimate else None,
        "gflops_note": "THOP estimate for supported operators; custom tensor operations may be uncounted",
        "small_object_ap": small, "ap_small": small["ap50_95"] if small else None,
        "initialization_sha256": initialization,
        "loss_variant": provenance.get("loss_variant", "standard"),
        "precision_mode": provenance.get("precision", "unknown"),
        "initial_weights": provenance.get("initial_weights"),
        "precision": float(box.mp), "recall": float(box.mr),
        "f1_macro": float(np.mean(box.f1)) if len(box.f1) else 0.0,
        "map50": float(box.map50), "map50_95": float(box.map), "per_class": aps,
        "class_support": {name: support[index] for index, name in enumerate(CLASSES)},
        "parameters": sum(parameter.numel() for parameter in model.model.parameters()),
        "checkpoint_bytes": weights.stat().st_size,
        "validation_ms_per_image": dict(result.speed),
        "end_to_end_mean_ms": latency, "end_to_end_fps": 1000 / latency if latency else None,
        "benchmark_frames": len(times),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    keys = [name for name, value in aps.items() if value is not None]
    if keys:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.barh(keys, [aps[name]["ap50_95"] for name in keys], color="#147D72")
        ax.set(xlim=(0, 1), xlabel="AP at IoU 0.50–0.95", title="Per-class detection AP")
        fig.tight_layout()
        fig.savefig(output / "per_class.png", dpi=150)
        plt.close(fig)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--benchmark-frames", type=int, default=30)
    parser.add_argument("--exclude-source")
    parser.add_argument("--small-ap", action="store_true")
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
