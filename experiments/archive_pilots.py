"""Publish completed secondary CPU pilots with their reports and training receipts."""
import argparse
import json
from pathlib import Path
import shutil

from gallery.staging import staging

GROUPS = {
    "country": ("country-pilot", 4),
    "candidates": ("candidate-pilot", 7),
    "objectives": ("loss-pilot", 3),
}
LOGS = ("results.csv", "provenance.json", "training_steps.jsonl", "training_runtime.jsonl")


def load_group(work, name):
    folder, expected = GROUPS[name]
    source = work / folder
    reports = sorted(source.rglob("metrics.json"))
    if len(reports) != expected:
        raise ValueError(f"Expected {expected} {name} reports, found {len(reports)}.")
    items = []
    for path in reports:
        run = path.parent.name
        result = json.loads(path.read_text(encoding="utf-8"))
        scenario = path.parent.parent.parent
        prefix = scenario.relative_to(source)
        fit = scenario / "runs" / run.rsplit("-to-", 1)[0]
        items.append((path, prefix / run, fit, result))
    audits = {item[3]["audit_sha256"] for item in items}
    if len(audits) != 1 or None in audits:
        raise ValueError(f"{name} must share one verified split audit.")
    return items


def publish(work, destination, groups):
    for group in groups:
        items = load_group(work, group)
        group_root = destination / "reports" / group
        if group_root.exists():
            raise FileExistsError(group_root)
        group_root.parent.mkdir(parents=True, exist_ok=True)
        with staging(group_root.parent) as stage:
            lines = [f"# CPU pilot · {group}", "",
                     "These held-out measurements use one epoch from scratch, 160-pixel inputs, and seed 42.",
                     "", "| Fit | Evaluation | Variant | Objective | Images | mAP@50 | mAP@50:95 | Small AP |",
                     "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
            for source, key, fit, item in items:
                report = stage / key
                report.mkdir(parents=True)
                shutil.copyfile(source, report / "metrics.json")
                for log in LOGS:
                    shutil.copyfile(fit / log, report / log)
                small = (item.get("small_object_ap") or {}).get("ap50_95")
                area = f"{small:.4f}" if small is not None else "N/A"
                lines.append(f"| [{item['training_dataset']}]({key.as_posix()}/metrics.json) | "
                             f"{item['evaluation_dataset']} | {item['variant']} | {item['loss_variant']} | "
                             f"{item['images']} | {item['map50']:.4f} | {item['map50_95']:.4f} | {area} |")
            lines += ["", "N/A indicates the small-object AP has no ground-truth support.",
                      "The report JSON records class support and whether transfer excluded source groups.", ""]
            (stage / "README.md").write_text("\n".join(lines), encoding="utf-8")
            stage.rename(group_root)
        print(f"Published {len(items)} {group} reports to {group_root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("results/research-work"))
    parser.add_argument("--destination", type=Path, default=Path("results/research-update"))
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    args = parser.parse_args()
    publish(args.work, args.destination, args.groups)


if __name__ == "__main__":
    main()
