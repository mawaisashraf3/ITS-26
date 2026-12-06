"""Run a controlled ablation or multi-dataset matrix in fresh directories."""
import argparse
from pathlib import Path
import subprocess
import sys

from data.schema import MAPPINGS
from evaluation.evaluate import evaluate
from models.network import VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--benchmark-frames", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seeds", nargs="+", type=int, default=[26, 42, 97])
    parser.add_argument("--train-views", nargs="+", default=["rdd2022"])
    parser.add_argument("--test-views", nargs="+", default=["rdd2022"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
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
                    *([] if args.settings is None else ["--settings", str(args.settings.resolve(strict=True))])
                ], check=True)
                for target in args.test_views:
                    source_name = source.removesuffix("-balanced")
                    target_name = target.removesuffix("-balanced")
                    transfer = (source_name if source_name in MAPPINGS and target_name in MAPPINGS
                                and source_name != target_name else None)
                    evaluate(base / "weights/best.pt", args.prepared / f"{target}.yaml",
                             args.output / "reports" / f"{name}-to-{target}",
                             device=args.device, batch=args.batch, imgsz=args.imgsz,
                             benchmark_frames=args.benchmark_frames, exclude_source=transfer)


if __name__ == "__main__":
    main()
