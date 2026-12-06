"""Archive fresh measurements and extend the verified GitHub figure catalogue."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import shutil

import pandas as pd
from PIL import Image

from gallery.archive import Archive, Figure
from gallery.build import embed
from gallery.inputs import read_json
from gallery.protocol import architecture_figures, figures, label
from gallery.staging import staging
from gallery.style import styling
from gallery.verify import verify


def gather(source, published):
    if published.exists():
        raise FileExistsError(published)
    with staging(published.parent) as stage:
        rows, receipts = [], {}
        for report in sorted((source / "reports").glob("*/metrics.json")):
            row = {**read_json(report), "run": report.parent.name}
            run_name = row["run"].rsplit("-to-", 1)[0]
            work = source / "runs" / run_name
            target = stage / "training" / run_name
            target.mkdir(parents=True)
            for filename in ("results.csv", "provenance.json", "training_steps.jsonl", "training_runtime.jsonl"):
                shutil.copyfile(work / filename, target / filename)
            directory = stage / "reports" / row["run"]
            directory.mkdir(parents=True)
            shutil.copyfile(report, directory / "metrics.json")
            rows.append(row)
            last = pd.read_csv(work / "results.csv").iloc[-1]
            receipts[row["run"]] = {
                "runtime": json.loads((work / "training_runtime.jsonl").read_text(encoding="utf-8").splitlines()[0]),
                "steps": json.loads((work / "training_steps.jsonl").read_text(encoding="utf-8").splitlines()[-1]),
                "last_epoch": {key.strip(): float(value) for key, value in last.items()},
            }
        if len(rows) != 12 or len({row["audit_sha256"] for row in rows}) != 1:
            raise ValueError("Expected 12 completed CPU reports on one shared audit.")
        (stage / "receipts.json").write_text(json.dumps(receipts, indent=2)+"\n", encoding="utf-8")
        scores = ("precision", "recall", "f1_macro", "map50", "map50_95")
        by_seed = {}
        for variant in ("baseline", "proposed-matched"):
            cohort = [r for r in rows if label(r) == variant]
            if {row["seed"] for row in cohort} != {42, 43, 44}:
                raise ValueError(f"Expected 3 seeds for {variant}.")
            by_seed[variant] = {"seeds": [42, 43, 44],
                                "metrics": {key: {"mean": mean(r[key] for r in cohort),
                                                    "sample_sd": stdev(r[key] for r in cohort)}
                                            for key in scores}}
        (stage / "seed-summary.json").write_text(json.dumps(by_seed, indent=2)+"\n", encoding="utf-8")
        lines = ["# Updated Czech CPU pilot", "",
                 "One epoch from scratch at 160 pixels. The provisional Czech test list has 11 images and seven annotations.", "",
                 "| Model | Seed | mAP@50 | mAP@50:95 | Small AP | GFLOPs |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in rows:
            small = (row.get("small_object_ap") or {}).get("ap50_95")
            flops = row.get("gflops")
            small_value = "N/A" if small is None else f"{small:.4f}"
            flop_value = "N/A" if flops is None else f"{flops:.3f}"
            lines.append(f"| [{label(row)}](reports/{row['run']}/metrics.json) | {row['seed']} | "
                         f"{row['map50']:.4f} | {row['map50_95']:.4f} | {small_value} | {flop_value} |")
        lines += ["", "N/A for small AP indicates no labeled small boxes for the selected original-pixel bin or no reported support.",
                  "", "[Three-seed mean and sample SD](seed-summary.json) · [Optimizer receipts](receipts.json)", ""]
        (stage / "README.md").write_text("\n".join(lines), encoding="utf-8")
        stage.rename(published)
    return rows, receipts


def extend(root, readme, rows, receipts):
    record = read_json(root / "manifest.json")
    if any("updated-ablation-test" in item["file"] for item in record["figures"]):
        raise ValueError("This gallery already contains the updated protocol.")
    styling()
    with staging(root.parent) as stage:
        archive = Archive(stage)
        archive.items = [Figure(**item) for item in record["figures"]]
        for item in archive.items:
            with Image.open(root / item.file) as image:
                archive.digests.add(hashlib.sha256(image.convert("RGB").tobytes()).hexdigest())
        architecture_figures(archive)
        figures(archive, rows, receipts)
        updated = archive.complete(minimum=50, minimum_model=50)
        for file in stage.glob("*.png"):
            destination = root / file.name
            if destination.exists():
                raise FileExistsError(destination)
            shutil.copyfile(file, destination)
        for filename in ("README.md", "manifest.json"):
            shutil.copyfile(stage / filename, root / filename)
        prefix = root.resolve().relative_to(readme.resolve().parent).as_posix() + "/"
        embed(readme, updated, prefix)
    return verify(root, readme, minimum_model=50)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--published", type=Path, default=Path("results/research-update"))
    parser.add_argument("--gallery", type=Path, default=Path("results/gallery"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()
    rows, receipts = gather(args.source, args.published)
    print(f"Verified {extend(args.gallery, args.readme, rows, receipts)} captioned figures.")


if __name__ == "__main__":
    main()
