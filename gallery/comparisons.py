"""Compare measured ablations under named protocols."""
import numpy as np

from gallery.style import AMBER, BLUE, PALETTE, TEAL, figure

GROUP = "Ablations and comparisons"
VARIANTS = ("baseline", "p2", "attention", "fusion", "proposed")


def measured(keys, reports):
    return [reports[key] for key in keys]


def heatmap(ax, values, row_labels, col_labels, *, accuracy=False):
    values = np.asarray(values, dtype=float)
    observed = values[np.isfinite(values)]
    maximum = max(.01, float(observed.max())) if observed.size else .01
    ax.imshow(values, cmap="Blues", vmin=0, vmax=maximum, aspect="auto")
    ax.set(yticks=np.arange(len(row_labels)), yticklabels=row_labels,
           xticks=np.arange(len(col_labels)), xticklabels=col_labels)
    ax.tick_params(axis="x", labelrotation=22)
    ax.grid(False)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            label = (f"{value:.4f}" if accuracy else f"{value:g}") if np.isfinite(value) else "N/A"
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if value > maximum * .6 else "#183646")


def figures(archive, reports, runs):
    keys = [f"rdd2022-{variant}-s26-to-rdd2022" for variant in VARIANTS]
    data = measured(keys, reports)
    sources = tuple(f"results/pilot/{key}/metrics.json" for key in keys)
    fig, ((ax,),) = figure("Czech architecture ablation", "Held-out scores · 160 px · matched three-epoch pilot", size=(10, 4.8))
    metrics = ("precision", "recall", "f1_macro", "map50", "map50_95")
    heatmap(ax, [[row[key] for key in metrics] for row in data], VARIANTS,
            ["Precision", "Recall", "Macro F1", "mAP@50", "mAP@50:95"], accuracy=True)
    archive.save(fig, "czech-ablation-metrics", GROUP, "Five-way Czech architecture ablation",
                 "All five measured accuracy rows were zero on this provisional test set.", *sources)

    fig, axes = figure("Model footprint after training", "Fused graph parameters and actual stripped checkpoint sizes",
                       cols=2, size=(10, 4.6))
    for ax, key, factor, label in ((axes[0, 0], "parameters", 1e6, "Parameters (millions)"),
                                   (axes[0, 1], "checkpoint_bytes", 2 ** 20, "Checkpoint size (MiB)")):
        bars = ax.barh(VARIANTS, [row[key] / factor for row in data], color=TEAL)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xlabel(label)
        ax.margins(x=.23)
        ax.invert_yaxis()
    archive.save(fig, "ablation-model-footprint", GROUP, "Measured model and checkpoint footprint",
                 "Parameter counts come from the fused inference graphs. The checkpoint bytes come from the actual local weight files.", *sources)

    fig, axes = figure("CPU timing by architecture", "Same Czech test view · profiling and batch-one measurements",
                       cols=2, size=(11, 4.8))
    bottom = np.zeros(len(data))
    for color, stage in zip((AMBER, BLUE, TEAL), ("preprocess", "inference", "postprocess")):
        series = [row["validation_ms_per_image"][stage] for row in data]
        axes[0, 0].barh(VARIANTS, series, left=bottom, label=stage, color=color)
        bottom += series
    axes[0, 0].set_xlabel("Validation milliseconds per image")
    axes[0, 0].invert_yaxis()
    axes[0, 0].legend(fontsize=8)
    bars = axes[0, 1].barh(VARIANTS, [row["end_to_end_mean_ms"] for row in data], color=TEAL)
    axes[0, 1].bar_label(bars, fmt="%.1f", padding=3)
    axes[0, 1].margins(x=.25)
    axes[0, 1].set_xlabel("Batch-one file-to-prediction milliseconds")
    axes[0, 1].invert_yaxis()
    archive.save(fig, "czech-runtime-breakdown", GROUP, "Czech pilot CPU timing breakdown",
                 "Validation timings are stage measurements. Batch-one timing additionally includes file decoding and is based on eight timed images.", *sources)

    fig, axes = figure("Source-to-target evaluation matrix", "Individual and pooled fits · 3 epochs · 160 px",
                       cols=2, size=(11, 4.8))
    target = ("rdd2022", "uav-pdd2023")
    sources_used = ("rdd2022", "uav-pdd2023", "pooled")
    evidence = []
    for ax, variant in zip(axes[0], ("baseline", "proposed")):
        matrix = []
        for fit in sources_used:
            values = []
            for test in target:
                key = f"{fit}-{variant}-s26-to-{test}"
                row = reports[key]
                evidence.append(f"results/pilot/{key}/metrics.json")
                values.append(row["map50_95"])
            matrix.append(values)
        heatmap(ax, matrix, sources_used, target, accuracy=True)
        ax.set(title=variant.title(), xlabel="Held-out target")
    archive.save(fig, "source-target-matrix", GROUP, "Individual and pooled source-to-target matrix",
                 "Cells show measured mAP@50:95. Source-to-source transfer uses the shared audit, while pooled rows evaluate held-out source views.", *evidence)

    fig, axes = figure("Baseline versus proposed on the longer UAV schedule",
                       "Matched 15-epoch, 160 px fits · validation losses", cols=3, size=(10, 4.4))
    evidence = []
    for color, variant in zip((BLUE, TEAL), ("baseline", "proposed")):
        run = runs[f"uav-pdd2023-{variant}-extended-s26"]
        evidence.append(run.evidence)
        t = run.table
        for loss, ax in zip(("box", "cls", "dfl"), axes[0]):
            ax.plot(t["epoch"], t[f"val/{loss}_loss"], ".-", label=variant, color=color)
            ax.set(title=f"Validation {loss.upper()}", xlabel="Epoch")
            ax.legend(fontsize=8)
    archive.save(fig, "extended-uav-validation", GROUP, "Matched baseline and proposed validation losses",
                 "The curves are compared under the same pilot schedule. A loss decrease alone does not establish an AP gain.", *evidence)

    fig, axes = figure("Training and validation with oversampling",
                       "Czech proposed architecture · identical split audit", cols=3, size=(10, 4.4))
    evidence = []
    for color, name, label in ((BLUE, "rdd2022-proposed-s26", "ordinary"),
                                (TEAL, "rdd2022-balanced-proposed-s26", "balanced")):
        run = runs[name]
        evidence.append(run.evidence)
        t = run.table
        for loss, ax in zip(("box", "cls", "dfl"), axes[0]):
            ax.plot(t["epoch"], t[f"val/{loss}_loss"], "o-", label=label, color=color)
            ax.set(title=f"Validation {loss.upper()}", xlabel="Epoch", xticks=t["epoch"])
            ax.legend(fontsize=8)
    archive.save(fig, "balanced-ablation-loss", GROUP, "Balancing ablation validation losses",
                 "Both runs share the same held-out data. The oversampling intervention changes training exposures, and both models measured zero test AP.", *evidence)

    fresh = [name for name in reports if name.startswith("320-")]
    if fresh:
        if len(fresh) != 3:
            raise ValueError("The matched 320 px comparison requires all three checkpoints.")
        data = measured(fresh, reports)
        labels = [row["variant"] for row in data]
        fig, axes = figure("Width-controlled UAV ablation", "Fresh 320 px fits · six epochs · seed 26",
                           cols=2, size=(10.6, 4.9))
        heatmap(axes[0, 0], [[row[k] for k in ("precision", "recall", "map50", "map50_95")] for row in data],
                labels, ["Precision", "Recall", "mAP@50", "mAP@50:95"], accuracy=True)
        bars = axes[0, 1].barh(labels, [row["parameters"] / 1e6 for row in data], color=TEAL)
        axes[0, 1].bar_label(bars, fmt="%.3f", padding=3)
        axes[0, 1].set_xlabel("Fused parameters (millions)")
        axes[0, 1].margins(x=.28)
        axes[0, 1].invert_yaxis()
        archive.save(fig, "width-controlled-uav-ablation", GROUP, "320 px width-controlled UAV ablation",
                     "Baseline, width-matched P2, and width-matched proposed trained on the same UAV data and schedule. Scores are held-out smoke measurements.",
                     *(f"results/gallery-320/reports/{key.removeprefix('320-')}/metrics.json" for key in fresh))
