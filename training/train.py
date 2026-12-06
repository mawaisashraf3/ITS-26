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

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/training.yaml")
    parser.add_argument("--project", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--name")
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=26)
    parser.add_argument("--resume", type=Path)
    for option in ("epochs", "imgsz", "batch", "workers"):
        parser.add_argument(f"--{option}", type=int)
    args = parser.parse_args()
    if args.resume:
        RoadTrainer(overrides=dict(resume=str(args.resume.resolve(strict=True)),
                                   device=args.device)).train()
        return
    if not args.data:
        parser.error("--data is required for a new run")
    data = args.data.resolve(strict=True)
    audit = data.parent / "audit.json"
    if audit.exists():
        verify(data)
    config = yaml.safe_load(args.settings.read_text(encoding="utf-8"))
    config.update({key: value for key, value in vars(args).items()
                   if key in {"epochs", "imgsz", "batch", "workers"} and value is not None})
    config.update(model=str(CONFIGS / f"{args.variant}.yaml"), data=str(data),
                  project=str(args.project.resolve()), name=args.name or args.variant, device=args.device,
                  seed=args.seed, plots=True, mode="train", task="detect")
    trainer = RoadTrainer(overrides=config)
    files = [data, args.settings, Path(config["model"])]
    if audit.exists():
        files.append(audit)
    provenance = {
        "variant": args.variant, "dataset": data.stem, "seed": args.seed,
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
