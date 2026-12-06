"""Additional comparisons of observed score and optimization behavior."""
import numpy as np

from gallery.replay import FLOOR, paired
from gallery.style import AMBER, BLUE, PALETTE, TEAL, figure

GROUP = "Ablations and comparisons"


def fit_gaps(archive, runs):
    variants = ("baseline", "p2", "attention", "fusion", "proposed")
    selected = [runs[f"rdd2022-{variant}-s26"] for variant in variants]
    fig, axes = figure("Train-to-validation loss gaps", "Final logged epoch · matched Czech architecture ablations",
                       cols=3, size=(11, 4.6))
    for ax, loss in zip(axes[0], ("box", "cls", "dfl")):
        gap = [run.table[f"val/{loss}_loss"].iloc[-1] - run.table[f"train/{loss}_loss"].iloc[-1] for run in selected]
        ax.barh(variants, gap, color=[TEAL if x >= 0 else AMBER for x in gap])
        ax.axvline(0, color="#78909C", lw=1)
        ax.set(title=f"{loss.upper()} loss", xlabel="Validation minus training")
        ax.invert_yaxis()
    archive.save(fig, "czech-loss-gaps", GROUP, "Final train-to-validation loss gaps",
                 "Three measured objective gaps by architecture. The pilot sample is too small to interpret these gaps as generalization performance.",
                 *(run.evidence for run in selected))


def fresh_trajectory(archive, runs):
    selected = [run for run in runs.values() if run.name.startswith("320-")]
    if not selected:
        return
    fig, axes = figure("Optimization under the width-controlled protocol",
                       "Fresh UAV 320 px run · observed losses at each epoch", cols=2, size=(10.5, 4.6))
    for run, color in zip(selected, PALETTE):
        for ax, column, label in ((axes[0, 0], "train/box_loss", "Training localization loss"),
                                   (axes[0, 1], "val/cls_loss", "Validation classification loss")):
            ax.plot(run.table["epoch"], run.table[column], "o-", color=color,
                    label=run.provenance["variant"], ms=4)
            ax.set(xlabel="Epoch", title=label)
            ax.legend(fontsize=8)
    archive.save(fig, "width-controlled-optimization", GROUP, "320 px width-controlled training trajectories",
                 "The three variants share image size, dataset, seed and training schedule. Each marker is a logged epoch.",
                 *(run.evidence for run in selected))


def replay_figures(archive, replayed):
    group = "Confidence and localization diagnostics"
    source = tuple(f"checkpoint: {item.checkpoint.key} · SHA-256 {item.checkpoint.sha256}" for item in replayed)
    czech_base, czech_proposed, uav_base, uav_proposed, dense = replayed
    fig, ((ax,),) = figure("Distribution of low-confidence predictions",
                           "UAV held-out images · actual post-NMS score distributions")
    for item, color, name in zip((uav_base, uav_proposed, dense), (BLUE, AMBER, TEAL),
                                  ("Extended baseline", "Extended proposed", "Dense proposed")):
        values = sorted(pred.confidence for rows in item.predictions.values() for pred in rows)
        if values:
            ax.plot(values, np.arange(1, len(values)+1) / len(values), color=color, lw=2, label=name)
    ax.axvline(.001, color="#293D4B", ls="--", label="Published validation floor")
    ax.set(xscale="log", xlabel="Confidence", ylabel="Cumulative fraction")
    ax.legend()
    archive.save(fig, "uav-score-distributions", group, "Aerial post-NMS confidence distributions",
                 "The ECDFs include actual candidates above the 0.0001 replay floor. They summarize scores independently of matching.",
                 *source[2:])

    fig, ((ax,),) = figure("Confidence on Czech background images", "Maximum score per image with no target label")
    negative = [path for path, boxes in czech_base.targets.items() if not boxes]
    x = np.arange(len(negative))
    for index, (item, color, label) in enumerate(((czech_base, BLUE, "Baseline"),
                                                (czech_proposed, TEAL, "Proposed"))):
        vals = [max((pred.confidence for pred in item.predictions[path]), default=0) for path in negative]
        ax.bar(x + (index - .5) * .34, vals, .33, color=color, label=label)
    ax.axhline(.001, color=AMBER, ls="--", label="Published validation floor")
    ax.set(xticks=x, xticklabels=[path.stem for path in negative], xlabel="Prepared image ID",
           ylabel="Maximum candidate confidence")
    ax.legend()
    archive.save(fig, "background-max-confidence", group, "Confidence on Czech background images",
                 "A zero means the replay emitted no candidate above the floor for that image. Backgrounds are defined by the mapped annotations.",
                 *source[:2], "Czech held-out labels")

    fig, ((ax,),) = figure("Localization sensitivity to match IoU", "UAV test labels · fixed confidence floor 0.0001")
    ious = np.array([.1, .2, .25, .35, .45, .5, .6, .7, .75])
    experiments = ((uav_base, True, BLUE, "Extended baseline · class agnostic"),
                   (dense, True, TEAL, "Dense proposed · class agnostic"),
                   (dense, False, AMBER, "Dense proposed · class aware"))
    for item, agnostic, color, label in experiments:
        counts = [sum(idx is not None for _, _, idx, _ in paired(item, cutoff=FLOOR, threshold=iou,
                                                                agnostic=agnostic)) for iou in ious]
        ax.plot(ious, np.array(counts) / item.support(), "o-", color=color, label=label)
    ax.axvline(.5, color="#8795A1", ls="--")
    ax.set(xlabel="Minimum matching IoU", ylabel="Fraction of ground-truth boxes matched")
    ax.legend()
    archive.save(fig, "iou-sensitivity", group, "Sensitivity to the IoU match threshold",
                 "Greedy one-to-one match fractions are recomputed at each overlap threshold. Looser thresholds reveal coarse localization.",
                 *source[2:])
