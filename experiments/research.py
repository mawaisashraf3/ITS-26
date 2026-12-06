"""Run named, controlled research groups through the tested experiment matrix."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def commands(spec, group, prepared, output, device, weight_n=None, weight_s=None, precision="auto"):
    common = spec["common"]
    plan = []
    for name, row in spec["groups"][group].items():
        settings = ROOT / row.get("settings", common["settings"])
        command = [sys.executable, "-m", "experiments.matrix", "--prepared", str(prepared),
                   "--output", str(output / name), "--device", device, "--settings", str(settings),
                   "--epochs", str(row.get("epochs", common["epochs"])),
                   "--imgsz", str(row.get("imgsz", common["imgsz"])),
                   "--batch", str(row.get("batch", common["batch"])),
                   "--train-views", row.get("train", common["train"]),
                   "--test-views", *row.get("targets", common["targets"]),
                   "--variants", row["variant"], "--seeds", *map(str, row.get("seeds", common["seeds"])),
                   "--loss", row.get("loss", "standard"), "--precision", precision, "--small-ap"]
        weights = weight_s if row["variant"] == "yolov8s" else weight_n
        if weights:
            command.extend(("--weights", str(weights.resolve(strict=True))))
        plan.append({"name": name, "command": command})
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research-plan.yaml")
    parser.add_argument("--group", default="core")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--weights-n", type=Path)
    parser.add_argument("--weights-s", type=Path)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    spec = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.group not in spec["groups"]:
        parser.error(f"Expected a group from {tuple(spec['groups'])}.")
    plan = commands(spec, args.group, args.prepared.resolve(), args.output.resolve(), args.device,
                    args.weights_n, args.weights_s, args.precision)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    for item in plan:
        subprocess.run(item["command"], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
