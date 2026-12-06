"""Run a controlled ablation or multi-dataset matrix in fresh directories."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from data.schema import valid_source
from evaluation.evaluate import NoIndependentSamples, evaluate
from models.network import PILOT_VARIANTS, VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--loss", choices=("standard", "focal", "class-weighted", "mpdiou"))
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"))
    parser.add_argument("--small-ap", action="store_true")
    parser.add_argument("--benchmark-frames", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--train-views", nargs="+", default=["rdd2022"])
    parser.add_argument("--test-views", nargs="+", default=["rdd2022"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(PILOT_VARIANTS))
    args = parser.parse_args()
    args.prepared = args.prepared.resolve(strict=True)
    args.output = args.output.resolve()
    for view in set(args.train_views + args.test_views):
        if Path(view).name != view:
            parser.error(f"Invalid view name: {view}")
        if not (args.prepared / f"{view}.yaml").is_file():
            parser.error(f"Missing prepared view: {view}")
    for source in args.train_views:
        for seed in args.seeds:
            for variant in args.variants:
                name = f"{source}-{variant}-s{seed}"
                base = args.output / "runs" / name
                if base.exists():
                    raise FileExistsError(base)
                subprocess.run([
                    sys.executable, "-m", "training.train", "--variant", variant,
                    "--data", str(args.prepared / f"{source}.yaml"),
                    "--project", str(base.parent), "--name", name,
                    "--device", args.device, "--seed", str(seed),
                    "--epochs", str(args.epochs), "--imgsz", str(args.imgsz),
                    "--batch", str(args.batch),
                    *([] if args.settings is None else ["--settings", str(args.settings.resolve(strict=True))]),
                    *([] if args.weights is None else ["--weights", str(args.weights.resolve(strict=True))]),
                    *([] if args.loss is None else ["--loss", args.loss]),
                    *([] if args.precision is None else ["--precision", args.precision]),
                ], check=True)
                for target in args.test_views:
                    source_name = source.removesuffix("-balanced")
                    target_name = target.removesuffix("-balanced")
                    transfer = (source_name if valid_source(source_name) and valid_source(target_name)
                                and source_name != target_name else None)
                    report = args.output / "reports" / f"{name}-to-{target}"
                    try:
                        evaluate(base / "weights/best.pt", args.prepared / f"{target}.yaml", report,
                                 device=args.device, batch=args.batch, imgsz=args.imgsz,
                                 benchmark_frames=args.benchmark_frames, exclude_source=transfer, small_ap=args.small_ap)
                    except NoIndependentSamples as exc:
                        report.mkdir(parents=True, exist_ok=False)
                        details = {"training": source, "evaluation": target, "reason": str(exc)}
                        (report / "skipped.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
                        print(f"Skipped {name} to {target}. {exc}")


if __name__ == "__main__":
    main()
