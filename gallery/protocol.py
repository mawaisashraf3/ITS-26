"""Render independent model diagrams and the measured updated CPU protocol."""
import numpy as np

from gallery.architecture import graph, operator
from gallery.comparisons import heatmap
from gallery.style import AMBER, BLUE, PALETTE, TEAL, figure

GROUP = "Updated research protocol"
LABELS = ("baseline", "yolov8s", "p2-matched", "attention", "scconv", "fusion",
          "proposed-matched", "balanced baseline")


def architecture_figures(archive):
    graph(archive, "yolov8s")
    for slug, title, steps, source in (
        ("gam", "GAM channel and spatial attention",
         ["NCHW input", "Per-location channel MLP", "Apply channel gate",
          "Grouped spatial convolutions", "Shuffle and gate"], "models/attention.py"),
        ("ema", "EMA attention cross-spatial weighting",
         ["Group channels", "Coordinate path and local 3×3", "Spatial averages",
          "Cross-path affinities", "Sigmoid reweighting"], "models/attention.py"),
        ("scconv", "C2f bottleneck reconstruction",
         ["Bottleneck features", "Group normalization and gating", "Split and reconstruct",
          "Grouped and pointwise paths", "Weighted channel merge"], "models/reconstruction.py"),
        ("gsconv", "GSConv and Slim-Neck",
         ["Primary convolution", "Depthwise feature expansion", "Interleave channels",
          "Light cross-stage paths", "Project concatenation"], "models/slim_neck.py"),
        ("optional", "Optional feature experiments",
         ["SOM · spatial star gate", "MAF · input-grid gating", "Haar · subband gains"],
         "models/optional.py"),
    ):
        operator(archive, slug + "-independent-operator", title, steps,
                 "Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.",
                 source)


def label(row):
    return "balanced baseline" if row["training_dataset"].endswith("-balanced") else row["variant"]


def figures(archive, rows, receipts):
    ordered = sorted([row for row in rows if row["seed"] == 42], key=lambda row: LABELS.index(label(row)))
    names = [label(row) for row in ordered]
    sources = tuple(f"results/research-update/reports/{row['run']}/metrics.json" for row in ordered)

    fig, ((ax,),) = figure("Updated protocol · seed 42 ablation",
                           "Eight actual Czech pilot runs · one epoch · held-out evaluation", size=(10, 5.1))
    keys = ("precision", "recall", "f1_macro", "map50", "map50_95")
    heatmap(ax, [[row[key] for key in keys] for row in ordered], names,
            ("Precision", "Recall", "Macro F1", "mAP@50", "mAP@50:95"), accuracy=True)
    archive.save(fig, "updated-ablation-test", GROUP, "Updated protocol held-out ablation",
                 "The balanced baseline uses a distinct training view. Every row has the same audited Czech test list.", *sources)

    cohorts = [[row for row in rows if label(row) == name] for name in ("baseline", "proposed-matched")]
    if any({row["seed"] for row in part} != {42, 43, 44} for part in cohorts):
        raise ValueError("The updated protocol expects three completed seeds per control.")
    fig, axes = figure("Three-seed baseline and integrated pair", "Actual held-out scores · one-epoch CPU smoke cohort",
                       cols=2, size=(10, 4.4))
    for ax, field, title in zip(axes[0], ("map50", "map50_95"), ("mAP@50", "mAP@50:95")):
        for index, part in enumerate(cohorts):
            vals = [row[field] for row in part]
            for shift, row in zip((-.14, 0, .14), part):
                ax.scatter(index+shift, row[field], color=PALETTE[row["seed"]-42], zorder=3)
            mean, sd = np.mean(vals), np.std(vals, ddof=1)
            ax.text(index, mean+.018, f"{mean:.4f} ± {sd:.4f}", ha="center")
        ax.set(xticks=(0, 1), xticklabels=("YOLOv8n", "Proposed matched"), title=title, ylim=(-.015, .1))
    archive.save(fig, "updated-three-seed-ap", GROUP, "Three-seed means and sample deviations",
                 "Dots show seeds 42, 43 and 44. Labels show mean ± sample standard deviation on the same held-out pilot.",
                 "results/research-update/seed-summary.json")

    fig, axes = figure("Training system counts directly from optimizer callbacks",
                       "One epoch per run · seed 42 · CUDA-free CPU pilot", cols=2, size=(11, 5.3))
    x = np.arange(len(names))
    for i, (field, legend) in enumerate((("iterations", "Mini-batches"), ("actual_optimizer_updates", "Optimizer updates"))):
        vals = [receipts[row["run"]]["steps"][field] for row in ordered]
        bars = axes[0, 0].barh(x + (i-.5)*.32, vals, .31, label=legend, color=(BLUE, TEAL)[i])
        axes[0, 0].bar_label(bars, padding=2, fontsize=7)
    axes[0, 0].set(yticks=x, yticklabels=names, xlabel="Count")
    axes[0, 0].margins(x=.22)
    axes[0, 0].invert_yaxis()
    axes[0, 0].legend()
    entries = [receipts[row["run"]]["runtime"]["training_list_entries"] for row in ordered]
    bars = axes[0, 1].barh(names, entries, color=AMBER)
    axes[0, 1].bar_label(bars, padding=2)
    axes[0, 1].margins(x=.18)
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("Training-list entries")
    archive.save(fig, "updated-optimizer-steps", GROUP, "Measured iterations, updates and class-aware sampling",
                 "Mini-batches come from trainer callbacks. A PyTorch optimizer post-hook counts real optimizer steps. The balanced run includes repeated training-list entries.",
                 "results/research-update/receipts.json")

    fig, axes = figure("Updated detector compute and footprint",
                       "Fused inference graph · 160 px · same CPU benchmark configuration", cols=3, size=(13, 5.7))
    for ax, field, divisor, title in zip(axes[0], ("parameters", "gflops", "checkpoint_bytes"),
                                        (1e6, 1, 2**20), ("Fused parameters (M)", "THOP GFLOPs", "Checkpoint MiB")):
        magnitudes = [row[field] / divisor if row.get(field) is not None else 0 for row in ordered]
        bars = ax.barh(names, magnitudes, color=TEAL)
        ax.bar_label(bars, labels=[f"{value:.3f}" if item.get(field) is not None else "N/A"
                                  for value, item in zip(magnitudes, ordered)], padding=2, fontsize=7)
        ax.set_xlabel(title)
        ax.margins(x=.21)
        ax.invert_yaxis()
    archive.save(fig, "updated-compute-footprint", GROUP, "Measured footprint and estimated FLOPs",
                 "The checkpoint bytes and parameter counts are measured. THOP covers supported operators and can omit custom tensor math.", *sources)

    fig, axes = figure("Final logged losses in the one-epoch architecture controls",
                       "Seed 42 · same split and initial optimizer schedule", cols=3, size=(12, 5.5))
    for ax, key in zip(axes[0], ("box", "cls", "dfl")):
        for index, split in enumerate(("train", "val")):
            vals = [receipts[row["run"]]["last_epoch"][f"{split}/{key}_loss"] for row in ordered]
            ax.barh(x + (index-.5)*.35, vals, .34, label=split, color=PALETTE[index])
        ax.set(yticks=x, yticklabels=names, title=key.upper(), xlabel="Logged loss")
        ax.invert_yaxis()
        ax.legend()
    archive.save(fig, "updated-objective-losses", GROUP, "Measured train and validation objective losses",
                 "One-epoch box, classification and distribution focal losses under the unchanged standard YOLOv8 objective.",
                 "results/research-update/receipts.json")

    fig, axes = figure("CPU performance on the updated benchmark", "Seed 42 · five images timed per report",
                       cols=2, size=(11, 5.1))
    for ax, key, ylabel in zip(axes[0], ("end_to_end_mean_ms", "end_to_end_fps"), ("Milliseconds", "Frames per second")):
        vals = [row[key] for row in ordered]
        bars = ax.barh(names, vals, color=BLUE)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.set_xlabel(ylabel)
        ax.margins(x=.22)
        ax.invert_yaxis()
    archive.save(fig, "updated-cpu-inference", GROUP, "Updated CPU timing and throughput",
                 "Batch-one timing includes image decoding, prediction and post-processing. This small run provides no accelerator benchmark.", *sources)

    classes = ("longitudinal_crack", "transverse_crack", "alligator_crack", "pothole")
    support = ordered[0]["class_support"]
    columns = tuple(f"{code}\n{support[key]} boxes" for code, key in zip(("D00", "D10", "D20", "D40"), classes))
    fig, ((ax,),) = figure("Per-class held-out AP at IoU 0.50",
                           "Seed 42 · all models evaluated on the same seven labeled boxes", size=(9, 5.3))
    scores = [[row["per_class"][key]["ap50"] if row["per_class"][key] else np.nan for key in classes]
              for row in ordered]
    heatmap(ax, scores, names, columns, accuracy=True)
    archive.save(fig, "updated-per-class-ap", GROUP, "Per-class AP and test support",
                 "Absent classes have undefined AP. The values for D00 and D20 are measured on four and three labeled boxes respectively.", *sources)

    fig, ((ax,),) = figure("Validation-style profiling on the held-out list",
                           "Seed 42 · batch-four evaluation · stage times per image", size=(10, 5.2))
    cumulative = np.zeros(len(ordered))
    for field, color in zip(("preprocess", "inference", "postprocess"), (AMBER, BLUE, TEAL)):
        duration = np.array([row["validation_ms_per_image"][field] for row in ordered])
        ax.barh(names, duration, left=cumulative, color=color, label=field.title())
        cumulative += duration
    ax.set_xlabel("Milliseconds per image")
    ax.invert_yaxis()
    ax.legend()
    archive.save(fig, "updated-profile-breakdown", GROUP, "Held-out evaluation runtime breakdown",
                 "Ultralytics measured each stage on the 11-image test list. The separate batch-one benchmark includes file decoding.", *sources)
