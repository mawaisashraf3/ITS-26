"""Aggregate completed reports and chart comparisons without filling missing runs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLUMNS = ["training_dataset", "evaluation_dataset", "variant", "split", "split_protocol",
           "audit_sha256", "imgsz", "batch", "device"]


def load_reports(folder):
    rows = []
    for path in sorted(folder.rglob("metrics.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if set(COLUMNS + ["map50_95", "map50"]).issubset(report):
            rows.append({**report, "report": str(path.relative_to(folder))})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = load_reports(args.reports)
    if table.empty:
        parser.error("No completed metrics.json reports")
    args.output.mkdir(parents=True, exist_ok=False)
    table.drop(columns=["per_class", "validation_ms_per_image"], errors="ignore").to_csv(
        args.output / "runs.csv", index=False)
    grouped = table.groupby(COLUMNS, dropna=False, sort=True)["map50_95"].agg(["count", "mean", "std"])
    grouped.to_csv(args.output / "comparison.csv")
    protocols = ["split", "split_protocol", "audit_sha256", "imgsz", "batch", "device"]
    for index, (_, subset) in enumerate(grouped.reset_index().groupby(protocols, dropna=False)):
        subset = subset.copy()
        subset["label"] = subset["training_dataset"] + " → " + subset["evaluation_dataset"] + " · " + subset["variant"]
        fig, ax = plt.subplots(figsize=(10, max(3, .45 * len(subset))))
        ax.barh(subset["label"], subset["mean"], xerr=subset["std"].fillna(0), color="#147D72")
        ax.set(xlim=(0, 1), xlabel="mAP@50:95 (mean ± sample SD)",
               title=f"{subset.iloc[0]['split']} · {subset.iloc[0]['split_protocol']}")
        fig.tight_layout()
        fig.savefig(args.output / f"comparison-{index + 1}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
