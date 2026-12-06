"""Train a single configured YOLOv8n variant or resume an interrupted run."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import torch
import ultralytics
import yaml

from data.verify_prepared import verify
from models.network import CONFIGS, VARIANTS, RoadTrainer
from models.objectives import LOSSES
from training.telemetry import Telemetry

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/training.yaml")
    parser.add_argument("--project", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--name")
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--loss", choices=LOSSES)
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"))
    parser.add_argument("--resume", type=Path)
    for option in ("epochs", "imgsz", "batch", "workers"):
        parser.add_argument(f"--{option}", type=int)
    args = parser.parse_args()
    if args.resume:
        if args.weights or args.loss or args.precision:
            parser.error("Resume reuses initialization, loss and precision recorded in the checkpoint.")
        trainer = RoadTrainer(overrides=dict(resume=str(args.resume.resolve(strict=True)), device=args.device))
        Telemetry(trainer)
        trainer.train()
        return
    if not args.data:
        parser.error("--data is required for a new run")
    data = args.data.resolve(strict=True)
    audit = data.parent / "audit.json"
    if audit.exists():
        verify(data)
    config = yaml.safe_load(args.settings.read_text(encoding="utf-8"))
    mode = args.loss or config.pop("loss_variant", "standard")
    precision = args.precision or config.pop("precision", "auto")
    config.pop("loss_variant", None)
    config.pop("precision", None)
    weights = args.weights or config.pop("initial_weights", None)
    config.pop("initial_weights", None)
    if mode not in LOSSES or precision not in {"auto", "fp32", "fp16", "bf16"}:
        parser.error("Invalid loss_variant or precision in the experiment settings.")
    if precision in {"fp16", "bf16"} and (args.device == "cpu" or not torch.cuda.is_available()):
        parser.error("The requested mixed precision needs a CUDA device.")
    if precision == "bf16":
        device = int(args.device.removeprefix("cuda:"))
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                parser.error("This CUDA device lacks native BF16 support.")
    if precision != "auto":
        config["amp"] = precision == "fp16"
    if weights:
        weights = Path(weights).resolve(strict=True)
    config.update({key: value for key, value in vars(args).items()
                   if key in {"epochs", "imgsz", "batch", "workers"} and value is not None})
    config.update(model=str(CONFIGS / f"{args.variant}.yaml"), data=str(data),
                  project=str(args.project.resolve()), name=args.name or args.variant, device=args.device,
                  seed=args.seed, plots=True, mode="train", task="detect")
    trainer = RoadTrainer(overrides=config)
    trainer.research_weights = weights
    trainer.research_options = {"loss_variant": mode, "research_precision": precision}
    Telemetry(trainer)
    files = [data, args.settings, Path(config["model"])]
    if audit.exists():
        files.append(audit)
    provenance = {
        "variant": args.variant, "dataset": data.stem, "seed": args.seed,
        "loss_variant": mode, "precision": precision,
        "initial_weights": weights.name if weights else None,
        "inputs_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files},
        "epochs": config.get("epochs"), "training_imgsz": config.get("imgsz"),
        "training_batch": config.get("batch"), "optimizer": config.get("optimizer"),
        "training_settings_sha256": hashlib.sha256(args.settings.read_bytes()).hexdigest(),
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "cuda": torch.version.cuda, "platform": platform.platform(),
        "split_protocol": "provisional" if not audit.exists() or
        json.loads(audit.read_text(encoding="utf-8"))["provisional"] else "capture-grouped",
    }
    (trainer.save_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    trainer.train()


if __name__ == "__main__":
    main()
