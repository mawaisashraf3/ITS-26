"""Visualize audited split support and geometry before model inference."""
from collections import Counter
import numpy as np
from PIL import Image

from data.schema import CLASSES
from evaluation.diagnostic_data import samples
from gallery.inputs import read_json
from gallery.style import AMBER, BLUE, PALETTE, SHORT, TEAL, figure

GROUP = "Dataset and split audit"
DATASETS = ("rdd2022", "uav-pdd2023")


def figures(archive, prepared, balanced):
    audit = read_json(prepared / "audit.json")
    records = [item for item in audit["records"] if not item["excluded"]]
    evidence = ("results/pilot/inventory/split_inventory.csv", "prepared audit.json")
    counts = Counter((item["source"], item["split"]) for item in records)
    x = np.arange(3)
    fig, ((ax,),) = figure("Images by split and dataset", "Audited pilot memberships")
    for index, name in enumerate(DATASETS):
        values = [counts[name, split] for split in ("train", "val", "test")]
        bars = ax.bar(x + (index - .5) * .34, values, .33, color=PALETTE[index], label=name)
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set(xticks=x, xticklabels=["Train", "Validation", "Test"], ylabel="Images")
    ax.legend()
    archive.save(fig, "split-image-counts", GROUP, "Images by split and dataset",
                 "Counts of included records in each provisional split. The two test subsets contain 11 Czech and 15 UAV images.", *evidence)

    fig, axes = figure("Class support on held-out images", "Zero support is explicit · measured labels", cols=2, size=(9, 4))
    for ax, name in zip(axes[0], DATASETS):
        support = Counter(CLASSES[box[0]] for item in records if item["source"] == name and item["split"] == "test"
                          for box in item["labels"])
        bars = ax.bar(SHORT, [support[key] for key in CLASSES], color=PALETTE[:4])
        ax.bar_label(bars, padding=2)
        ax.set(title=name, ylabel="Ground-truth boxes")
        ax.margins(y=.18)
    archive.save(fig, "test-class-support", GROUP, "Held-out class support",
                 "Class support is counted from the ground truth. No pothole labels occur in either pilot test set.", *evidence)

    fig, axes = figure("Projected size at three resolutions", "Aspect-preserving resize · ground truth only",
                       cols=2, size=(10, 4.3))
    for ax, name in zip(axes[0], DATASETS):
        source = read_json(archive.root.parent / "scale-audit" / f"{name}.json") if (
            archive.root.parent / "scale-audit" / f"{name}.json").is_file() else None
        if source is None:
            from evaluation.scale_audit import profile
            source = profile(prepared / f"{name}.yaml", [160, 320, 640])
        rows = [row for row in source["rows"] if row["split"] == "test"]
        bottom = np.zeros(len(rows))
        for index, key in enumerate(("small", "medium", "large")):
            observed = [row[key] for row in rows]
            ax.bar([str(row["image_size"]) for row in rows], observed, bottom=bottom,
                   label=key, color=PALETTE[index])
            bottom += observed
        ax.set(title=name, xlabel="Input size (pixels)", ylabel="Ground-truth boxes")
        ax.legend()
    archive.save(fig, "projected-box-scale", GROUP, "Projected box size by input resolution",
                 "The same held-out annotations are projected at 160, 320 and 640 pixels. Size bins use area cutoffs of 32² and 96² pixels².",
                 "results/scale-audit")

    fig, axes = figure("Width versus height at 160 px", "Held-out box geometry · perspective and elongation",
                       cols=2, size=(10, 4.7))
    for ax, name in zip(axes[0], DATASETS):
        shape = {category: ([], []) for category in CLASSES}
        for path, targets in samples(prepared / f"{name}.yaml", "test", 160):
            with Image.open(path) as sample:
                width, height = sample.size
            scale = 160 / max(width, height)
            for category, (x1, y1, x2, y2), _ in targets:
                shape[category][0].append((x2 - x1) * width * scale)
                shape[category][1].append((y2 - y1) * height * scale)
        for index, (category, (ws, hs)) in enumerate(shape.items()):
            if ws:
                ax.scatter(ws, hs, label=SHORT[index], s=22, alpha=.7, color=PALETTE[index])
        ax.set(title=name, xlabel="Projected box width (px)", ylabel="Projected box height (px)",
               xscale="log", yscale="log")
        ax.legend()
    archive.save(fig, "box-width-height", GROUP, "Projected box width and height",
                 "Each point is one measured ground-truth box. The log axes show very thin boxes that an area bin alone can hide.", *evidence)

    fig, ((ax,),) = figure("Boxes per held-out image", "Aerial tiles and street scenes have different label densities")
    for name, color in zip(DATASETS, (BLUE, TEAL)):
        density = sorted([len(item["labels"]) for item in records if item["source"] == name and item["split"] == "test"])
        ax.step(density, np.arange(1, len(density) + 1) / len(density), where="post",
                color=color, linewidth=2, label=name)
    ax.set(xlabel="Ground-truth boxes per image", ylabel="Cumulative fraction", ylim=(0, 1.06))
    ax.legend()
    archive.save(fig, "label-density", GROUP, "Ground-truth density per test image",
                 "Empirical distributions of annotated boxes per image, including backgrounds. Image-level samples should not be treated as independent boxes.", *evidence)

    if balanced is not None:
        exposures = []
        for view in ("rdd2022", "rdd2022-balanced"):
            labels = Counter(CLASSES[int(line.split()[0])]
                             for entry in (balanced / f"{view}-train.txt").read_text().splitlines()
                             for line in (balanced / "labels" / "train" / (entry.rsplit("/", 1)[-1].rsplit(".", 1)[0] + ".txt")).read_text().splitlines()
                             if line.strip())
            exposures.append([labels[key] for key in CLASSES])
        fig, ((ax,),) = figure("Class-balancing exposures", "Czech RDD2022 · actual training-list annotations")
        for index, label in enumerate(("Ordinary", "Balanced")):
            bars = ax.bar(np.arange(4) + (index - .5) * .34, exposures[index], .33,
                          color=(AMBER, TEAL)[index], label=label)
            ax.bar_label(bars, padding=2)
        ax.set(xticks=np.arange(4), xticklabels=SHORT, ylabel="Box exposures")
        ax.legend()
        archive.save(fig, "oversampling-exposures", GROUP, "Training-list class exposures",
                     "Repeated training images increase exposure for minority classes. These counts represent list entries, with original images retained.",
                     "prepared balanced and ordinary training lists", "docs/CRITICAL_ANALYSIS.md")
