"""Report unique prepared images and class support from a split audit."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.schema import CLASSES

SPLITS = ("train", "val", "test")


def summarize(audit, output):
    output.mkdir(parents=True, exist_ok=False)
    data = json.loads(audit.read_text(encoding="utf-8"))
    seen = set()
    image_counts, class_counts = Counter(), Counter()
    sources = sorted({item["source"] for item in data["records"]})
    for item in data["records"]:
        key = item["source"], item["sha256_rgb"]
        if item["excluded"] or key in seen:
            continue
        seen.add(key)
        source_split = item["source"], item["split"]
        image_counts[source_split] += 1
        class_counts.update((*source_split, label[0]) for label in item["labels"])
    with (output / "split_inventory.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("dataset", "split", "images", *CLASSES))
        for source in sources:
            for split in SPLITS:
                writer.writerow((source, split, image_counts[source, split],
                                 *(class_counts[source, split, i] for i in range(len(CLASSES)))))
    fig, panels = plt.subplots(1, len(sources), figsize=(max(5, 4.5 * len(sources)), 3.5),
                              squeeze=False)
    x = np.arange(len(CLASSES))
    colors = ("#127369", "#3B6C96", "#CB733E")
    for source, ax in zip(sources, panels[0]):
        for i, (split, color) in enumerate(zip(SPLITS, colors)):
            ax.bar(x + (i - 1) * .24, [class_counts[source, split, j] for j in x],
                   width=.24, label=split.capitalize(), color=color)
        ax.set_xticks(x, ["Longitudinal", "Transverse", "Alligator", "Pothole"], rotation=20)
        ax.set_title(source)
        ax.set_ylabel("Labeled boxes")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Annotation support by dataset and split")
    fig.tight_layout()
    fig.savefig(output / "split_inventory.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.audit, args.output)
