"""Render actual score, localization and confusion diagnostics from checkpoint replay."""
import numpy as np

from data.schema import CLASSES
from gallery.replay import FLOOR, best_overlaps, curve, paired
from gallery.style import AMBER, BLUE, PALETTE, SHORT, TEAL, figure

GROUP = "Confidence and localization diagnostics"


def figures(archive, dense, reference):
    claim = f"checkpoint: {dense.checkpoint.key} · SHA-256 {dense.checkpoint.sha256}"
    evidence = (claim, "results/diagnostics/uav-pdd2023-proposed-dense-s26.json", "UAV held-out labels")
    curves = [(name, curve(dense, category=name), SHORT[index], PALETTE[index])
              for index, name in enumerate(CLASSES) if dense.support(name)]
    curves.append((None, curve(dense), "Pooled predictions", "#142B3A"))
    for metric, title in (("precision", "Precision versus confidence"), ("recall", "Recall versus confidence"),
                          ("f1", "F1 versus confidence"), ("pr", "Precision–recall by observed class")):
        fig, ((ax,),) = figure(title, "Dense-update UAV checkpoint · actual ranked detections · IoU 0.50")
        for _, rows, label, color in curves:
            if len(rows) == 0:
                continue
            score, precision, recall = rows.T
            f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision),
                           where=(precision + recall) > 0)
            x, y = {"precision": (score, precision), "recall": (score, recall),
                    "f1": (score, f1), "pr": (recall, precision)}[metric]
            ax.step(x, y, where="post", label=label, color=color, alpha=.86, lw=1.4)
        ax.set(xlabel="Recall" if metric == "pr" else "Detector confidence",
               ylabel={"precision": "Precision", "recall": "Recall", "f1": "F1", "pr": "Precision"}[metric])
        if metric != "pr":
            ax.set_xscale("log")
            ax.axvline(.001, color=AMBER, ls="--", label="Original confidence floor")
        ax.legend()
        archive.save(fig, f"dense-{metric}", GROUP, title,
                     "Measured score groups from post-NMS predictions down to 0.0001. The axes expose the low-score region. Unsupported classes are omitted.",
                     *evidence)

    fig, ((ax,),) = figure("Best geometric overlap per ground-truth box",
                           "UAV test set · class ignored · actual post-NMS candidates")
    bins = np.linspace(0, 1, 21)
    ax.hist(best_overlaps(reference), bins=bins, color=BLUE, histtype="step", lw=2, label="Extended baseline")
    ax.hist(best_overlaps(dense), bins=bins, color=TEAL, histtype="step", lw=2, label="Dense proposed")
    ax.axvline(.5, color=AMBER, ls="--", label="IoU 0.50")
    ax.set(xlabel="Best IoU for each target", ylabel="Ground-truth boxes", yscale="symlog")
    ax.legend()
    archive.save(fig, "best-localization-overlap", GROUP, "Best geometric overlap per target",
                 "Each target is paired with its highest-IoU available candidate for this diagnostic. Candidate reuse is allowed here.",
                 *evidence, f"checkpoint: {reference.checkpoint.key} · SHA-256 {reference.checkpoint.sha256}")

    fig, ((ax,),) = figure("Class and background assignments", "Dense UAV replay · confidence ≥ 0.0001 · class-agnostic match at IoU 0.50")
    matrix = np.zeros((5, 5), dtype=int)
    found = set()
    for path, pred, index, _ in paired(dense, agnostic=True):
        true = 4 if index is None else CLASSES.index(dense.targets[path][index][0])
        matrix[true, CLASSES.index(pred.category)] += 1
        if index is not None:
            found.add((path, index))
    for path, boxes in dense.targets.items():
        for index, (category, _, _) in enumerate(boxes):
            if (path, index) not in found:
                matrix[CLASSES.index(category), 4] += 1
    image = ax.imshow(np.log1p(matrix), cmap="Blues", aspect="auto")
    ax.set(xticks=range(5), xticklabels=(*SHORT, "Missed"),
           yticks=range(5), yticklabels=(*SHORT, "Background"),
           xlabel="Predicted class", ylabel="Ground truth or unmatched prediction")
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="log(1 + count)")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if image.norm(np.log1p(matrix[i, j])) > .63 else "#183646")
    archive.save(fig, "background-confusion", GROUP, "Class and background confusion matrix",
                 "Unmatched predictions enter the background row and unmatched labels enter the missed column. Cell text shows raw counts.", *evidence)

    fig, ((ax,),) = figure("Which constraint removes matches?", "Dense UAV replay · greedy one-to-one matching")
    methods = [(False, .5, "Class-aware · IoU 0.50"), (True, .5, "Class-agnostic · IoU 0.50"),
               (True, .25, "Class-agnostic · IoU 0.25")]
    cuts = (.0001, .0003, .001, .003, .01)
    width = .24
    for n, (agnostic, threshold, label) in enumerate(methods):
        matches = [sum(index is not None for _, _, index, _ in paired(dense, cutoff=cut,
                       threshold=threshold, agnostic=agnostic)) for cut in cuts]
        bars = ax.bar(np.arange(len(cuts)) + (n - 1) * width, matches, width,
                      label=label, color=PALETTE[n])
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set(xticks=np.arange(len(cuts)), xticklabels=[f"{cut:g}" for cut in cuts],
           xlabel="Minimum confidence", ylabel="Matched ground-truth boxes")
    ax.margins(y=.19)
    ax.legend()
    archive.save(fig, "score-class-iou-constraints", GROUP, "Confidence, class and IoU constraints",
                 "The replay changes one matching constraint at a time. Relaxed localization and class-agnostic checks are exploratory diagnostics.", *evidence)
