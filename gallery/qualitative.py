"""Draw ground truth, real inference outputs and original activation visualizations."""
from collections import Counter

import cv2
from matplotlib.patches import Rectangle
import numpy as np

from data.schema import CLASSES
from inspection.frames import load_image
from gallery.activation import gradcam
from gallery.replay import paired
from gallery.style import SHORT, figure

GROUP = "Held-out images and activations"
GT = "#37D7B2"
PRED = "#FAC557"


def image(path):
    return cv2.cvtColor(load_image(path, 30_000_000), cv2.COLOR_BGR2RGB)


def box(ax, bounds, resolution, label, color, style="-"):
    height, width = resolution
    x1, y1, x2, y2 = bounds
    ax.add_patch(Rectangle((x1 * width, y1 * height), (x2 - x1) * width, (y2 - y1) * height,
                           fill=False, linestyle=style, edgecolor=color, lw=1.4))
    if label:
        near_top = y1 < .045
        ax.text(x1 * width + 1, y1 * height + 1, label, fontsize=6,
                va="top" if near_top else "bottom", clip_on=True,
                color="#163148", bbox={"facecolor": color, "edgecolor": "none", "alpha": .94, "pad": 1})


def annotate(ax, rgb, targets, predictions):
    ax.imshow(rgb)
    ax.axis("off")
    for category, bounds, _ in targets:
        idx = CLASSES.index(category)
        box(ax, bounds, rgb.shape[:2], SHORT[idx], GT)
    for item in predictions:
        category = SHORT[CLASSES.index(item.category)]
        box(ax, item.box, rgb.shape[:2], f"{category} · {item.confidence:.4f}", PRED, "--")


def selected(replay, n, *, backgrounds=False):
    candidates = [path for path, targets in replay.targets.items() if bool(targets) != backgrounds]
    return sorted(candidates, key=lambda path: (-len(replay.targets[path]), path.name))[:n]


def inputs_evidence(paths, sources):
    return tuple(str(sources[path.stem]["image"]) for path in paths)


def score_evidence(*replays):
    return tuple(f"checkpoint: {item.checkpoint.key} · SHA-256 {item.checkpoint.sha256}" for item in replays)


def compare(archive, dataset, baseline, proposed, sources, backgrounds=False):
    paths = selected(baseline, 3, backgrounds=backgrounds)
    if not paths:
        return
    mode = "Background examples" if backgrounds else "Annotated examples"
    label = f"{dataset} · {mode}"
    fig, axes = figure(label, "Ground truth (teal) · predictions (amber) · confidence ≥ 0.001",
                       rows=len(paths), cols=3, size=(9, 2.5 * len(paths) + .5))
    for row, path in zip(axes, paths):
        rgb = image(path)
        targets = baseline.targets[path]
        ax0, ax1, ax2 = row
        annotate(ax0, rgb, targets, ())
        ax0.set_title(f"Reference · audit ID {path.stem}")
        for ax, model, title in ((ax1, baseline, "Baseline"), (ax2, proposed, "Proposed")):
            predictions = sorted((item for item in model.predictions[path] if item.confidence >= .001),
                                 key=lambda item: -item.confidence)
            annotate(ax, rgb, (), predictions[:5])
            ax.set_title(f"{title} · {len(predictions)} predictions")
    qualifier = "background" if backgrounds else "annotated"
    archive.save(fig, f"{dataset}-{qualifier}-comparison", GROUP, label,
                 "Fixed selection by annotation count then audit ID. The panels show the five highest-scoring candidates at most. Column headings give actual totals.",
                 *inputs_evidence(paths, sources), *score_evidence(baseline, proposed), imagery=dataset)


def zoom(ax, rgb, bounds, *, pad=.32):
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = bounds
    px, py = max(.025, (x2 - x1) * pad), max(.025, (y2 - y1) * pad)
    ax.set(xlim=(max(0, x1 - px) * w, min(1, x2 + px) * w),
           ylim=(min(1, y2 + py) * h, max(0, y1 - py) * h))


def atlas(archive, dataset, replay, sources):
    chosen = {}
    for path, labels in replay.targets.items():
        for category, bounds, size in labels:
            area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
            if category not in chosen or area > chosen[category][0]:
                chosen[category] = (area, path, bounds, size)
    fig, axes = figure(f"{dataset} ground-truth detail", "Largest labeled test example per observed class",
                       cols=len(CLASSES), size=(10, 3.3))
    paths = []
    for idx, (ax, category) in enumerate(zip(axes[0], CLASSES)):
        if category in chosen:
            _, path, bounds, size = chosen[category]
            rgb = image(path)
            annotate(ax, rgb, [(category, bounds, size)], ())
            zoom(ax, rgb, bounds)
            paths.append(path)
            ax.set_title(f"{SHORT[idx]} · ID {path.stem}")
        else:
            ax.axis("off")
            ax.text(.5, .5, "No test label", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(SHORT[idx])
    archive.save(fig, f"{dataset}-ground-truth-atlas", GROUP, f"{dataset} ground-truth detail",
                 "These are dataset annotations on selected held-out crops. Empty tiles mark classes absent from the test view.",
                 *inputs_evidence(paths, sources), imagery=dataset, model_result=False)


def matched_details(archive, dense, sources):
    witnesses = sorted(((overlap, path, pred, index) for path, pred, index, overlap in paired(dense)
                        if index is not None), key=lambda row: (-row[0], row[1].name))
    if not witnesses:
        return
    selected_rows = witnesses[:4]
    fig, axes = figure("Low-confidence localization matches", "Dense UAV checkpoint · exploratory confidence floor 0.0001",
                       cols=len(selected_rows), size=(10, 3.6))
    paths = []
    for ax, (overlap, path, pred, index) in zip(axes[0], selected_rows):
        target = dense.targets[path][index]
        rgb = image(path)
        annotate(ax, rgb, [target], [pred])
        a, b = target[1], pred.box
        zoom(ax, rgb, (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])))
        ax.set_title(f"IoU {overlap:.2f} · ID {path.stem}")
        paths.append(path)
    archive.save(fig, "uav-low-confidence-matches", GROUP, "Low-confidence aerial localization matches",
                 "Selected actual IoU ≥ 0.50, class-correct matches provide a visual check. This intentionally selected plate does not represent typical accuracy.",
                 *inputs_evidence(paths, sources), *score_evidence(dense), imagery="uav-pdd2023")


def iou_example(archive, dense, sources):
    example = next((hit for hit in paired(dense) if hit[2] is not None), None)
    if example is None:
        return
    path, pred, index, overlap = example
    ref = dense.targets[path][index]
    rgb = image(path)
    truth, candidate = ref[1], pred.box
    x1, y1 = max(truth[0], candidate[0]), max(truth[1], candidate[1])
    x2, y2 = min(truth[2], candidate[2]), min(truth[3], candidate[3])
    shared = (x2 - x1) * (y2 - y1)
    areas = [(x[2] - x[0]) * (x[3] - x[1]) for x in (truth, candidate)]
    union = sum(areas) - shared
    bounds = (min(truth[0], candidate[0]), min(truth[1], candidate[1]),
              max(truth[2], candidate[2]), max(truth[3], candidate[3]))
    fig, ((left, right),) = figure("IoU on a measured matched detection",
                                   "Ground truth (teal) · detected box (amber)", cols=2, size=(8.3, 3.9))
    annotate(left, rgb, [ref], [pred])
    zoom(left, rgb, bounds)
    left.set_title(f"Held-out tile · audit ID {path.stem}")
    for rectangle, color, label in ((truth, GT, "Ground truth"), (candidate, PRED, "Detector")):
        x, y, a, b = rectangle
        right.add_patch(Rectangle((x, y), a-x, b-y, edgecolor=color, facecolor=color,
                                  linewidth=1.8, alpha=.37, label=label))
    right.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, facecolor="#5579AA", alpha=.65, label="Intersection"))
    left_x, top, right_x, bottom = bounds
    dx, dy = (right_x-left_x) * .25, (bottom-top) * .25
    right.set(xlim=(left_x-dx, right_x+dx), ylim=(bottom+dy, top-dy),
              title=f"Intersection ÷ union = {overlap:.3f}")
    right.legend(fontsize=7)
    right.axis("off")
    archive.save(fig, "measured-iou-example", GROUP, "IoU on a measured prediction",
                 f"An actual class-correct pair at confidence {pred.confidence:.5f}. The normalized intersection area is {shared:.6f} and union {union:.6f}.",
                 *inputs_evidence([path], sources), *score_evidence(dense), imagery="uav-pdd2023")


def activation(archive, baseline, dense, sources):
    path = selected(dense, 1)[0]
    category = Counter(row[0] for row in dense.targets[path]).most_common(1)[0][0]
    rgb = image(path)
    fig, axes = figure("Detector Grad-CAM on a held-out aerial tile",
                       f"Audit ID {path.stem} · class {SHORT[CLASSES.index(category)]} · layer 9", cols=3, size=(10, 3.8))
    annotate(axes[0, 0], rgb, dense.targets[path], ())
    axes[0, 0].set_title("Labeled reference")
    for ax, result, name in zip(axes[0, 1:], (baseline, dense), ("Extended baseline", "Dense proposed")):
        heat, score, peak = gradcam(result.checkpoint, rgb, CLASSES.index(category))
        ax.imshow(rgb)
        if peak:
            ax.imshow(heat, cmap="turbo", vmin=0, vmax=1, alpha=.55 * np.sqrt(heat))
        ax.axis("off")
        ax.set_title(f"{name}\nPeak class score {score:.5f}" + ("" if peak else " · zero CAM"))
    archive.save(fig, "uav-grad-cam", GROUP, "Detector Grad-CAM on an aerial tile",
                 "Standard Grad-CAM uses gradients of the highest pre-NMS score for the labeled class at layer 9. Heatmaps are normalized independently. Activations do not indicate a correct detection.",
                 *inputs_evidence([path], sources), *score_evidence(baseline, dense), imagery="uav-pdd2023")


def figures(archive, results, sources):
    czech_base, czech_proposed, aerial_base, aerial_proposed, dense = results
    compare(archive, "rdd2022", czech_base, czech_proposed, sources)
    compare(archive, "rdd2022", czech_base, czech_proposed, sources, backgrounds=True)
    compare(archive, "uav-pdd2023", aerial_base, aerial_proposed, sources)
    atlas(archive, "rdd2022", czech_base, sources)
    atlas(archive, "uav-pdd2023", dense, sources)
    matched_details(archive, dense, sources)
    iou_example(archive, dense, sources)
    activation(archive, aerial_base, dense, sources)



def matched_320_comparison(archive, replayed, sources):
    titles = ("Ground truth", "Baseline", "P2 width-matched", "Proposed width-matched")
    paths = selected(replayed[0], 3)
    fig, axes = figure("Fresh 320 px aerial models on identical tiles",
                       "Width-controlled fits · confidence ≥ 0.001 · measured post-NMS predictions",
                       rows=len(paths), cols=4, size=(11, 2.35 * len(paths) + .55))
    for row, path in zip(axes, paths):
        rgb = image(path)
        annotate(row[0], rgb, replayed[0].targets[path], ())
        row[0].set_title(f"{titles[0]} · ID {path.stem}")
        for ax, name, item in zip(row[1:], titles[1:], replayed):
            predictions = [det for det in item.predictions[path] if det.confidence >= .001]
            predictions.sort(key=lambda det: -det.confidence)
            annotate(ax, rgb, (), predictions[:5])
            ax.set_title(f"{name} · {len(predictions)} boxes")
    archive.save(fig, "width-controlled-320-overlays", GROUP, "Fresh 320 px aerial overlay comparison",
                 "The same label-rich held-out tiles are shown across all three freshly trained architectures. Each panel draws up to five actual candidates.",
                 *inputs_evidence(paths, sources), *score_evidence(*replayed), imagery="uav-pdd2023")
