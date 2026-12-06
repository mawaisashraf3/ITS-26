"""Generate original model-graph and operator illustrations from ITS-26 configs."""
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import torch
from ultralytics import YOLO
import yaml

from gallery.style import AMBER, BLUE, TEAL, VIOLET, figure
from models.network import CONFIGS, GALLERY_VARIANTS as VARIANTS, RoadModel, WeightedConcat

GROUP = "Architecture"


def block(axis, x, y, label, color, size=9):
    axis.text(x, y, label, ha="center", va="center", fontsize=size, zorder=3,
              bbox={"boxstyle": "round,pad=.38", "facecolor": color, "edgecolor": "#7A94A3"})


def arrow(axis, a, b, color="#7C909E", *, curve=0, shrink=12):
    axis.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8,
                                   connectionstyle=f"arc3,rad={curve}", color=color,
                                   linewidth=.8, shrinkA=shrink, shrinkB=shrink,
                                   zorder=2))


def graph(archive, name):
    path = CONFIGS / f"{name}.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    layers = cfg["backbone"] + cfg["head"]
    backbone_count = len(cfg["backbone"])
    detect = len(layers) - 1
    fig, ((ax,),) = figure(f"{name.title()} layer graph", "Dependencies read directly from its model YAML",
                           size=(10, 8.6))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    xy, half_widths = {}, {}
    for x, label, color in ((.18, "Backbone", BLUE), (.56, "Feature pyramid", TEAL), (.88, "Detection", AMBER)):
        ax.text(x, .975, label, color=color, weight="bold", ha="center")
    for index in range(detect + 1):
        if index < backbone_count:
            xy[index] = (.18, .89 - index * .085)
            half_widths[index] = .078 if index != cfg.get("attention") else .102
        elif index < detect:
            xy[index] = (.56, .9 - (index - backbone_count) * (.79 / (detect - backbone_count - 1)))
            half_widths[index] = .083
        else:
            xy[index] = (.88, .51)
            half_widths[index] = .101
    for index, (source, _, op, args) in enumerate(layers):
        inputs = source if isinstance(source, list) else [source]
        for previous in inputs:
            previous = index - 1 if previous == -1 else previous
            if previous >= 0:
                if xy[previous][0] != xy[index][0]:
                    start = (xy[previous][0] + half_widths[previous], xy[previous][1])
                    end = (xy[index][0] - half_widths[index], xy[index][1])
                    arrow(ax, start, end, TEAL, shrink=3)
                else:
                    curve = .17 if previous != index - 1 else 0
                    arrow(ax, xy[previous], xy[index], "#8296A4", curve=curve, shrink=8)
        label = op.rsplit(".", 1)[-1]
        if op in {"Conv", "C2f", "SPPF"}:
            label += f" · {int(args[0] * cfg['width_multiple'])} ch"
        if op == "Detect":
            label += " · " + ("/".join("P2 P3 P4 P5".split()) if len(inputs) == 4 else "P3/P4/P5")
        label += " + SimAM" if index == cfg.get("attention") else ""
        if index in cfg.get("weighted_fusion", ()):
            label = "WeightedConcat"
        fill = "#E4F0F7" if index < backbone_count else "#E7F3EC" if index < detect else "#FCEBD8"
        x, y = xy[index]
        span = half_widths[index]
        ax.add_patch(FancyBboxPatch((x - span, y - .019), span * 2, .038,
                                    boxstyle="round,pad=.002", facecolor=fill,
                                    edgecolor="#7A94A3", linewidth=.75, zorder=3))
        ax.text(x, y, f"{index}  {label}", ha="center", va="center", fontsize=8, zorder=4)
    archive.save(fig, f"{name}-layer-graph", GROUP, f"{name.title()} architecture",
                 "Layer indices, skip connections and the Detect inputs come from the actual model configuration.",
                 f"configs/models/{name}.yaml")


def operator(archive, slug, title, steps, caption, evidence):
    fig, ((ax,),) = figure(title, "Original explanatory diagram · implemented operators", size=(10, 3))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    pos = np.linspace(.115, .885, len(steps))
    for index, (x, label) in enumerate(zip(pos, steps)):
        block(ax, x, .53, label, ("#E4F0F7", "#E7F3EC", "#FCEBD8")[index % 3], 8)
    for a, b in zip(pos, pos[1:]):
        arrow(ax, (a + .08, .53), (b - .08, .53), shrink=2)
    archive.save(fig, slug, GROUP, title, caption, evidence)


def figures(archive, trained):
    for name in ("baseline", "proposed", "proposed-matched"):
        graph(archive, name)
    operator(archive, "simam-flow", "SimAM feature reweighting",
             ["SPPF tensor", "Squared deviation\nfrom spatial mean", "Per-channel\nvariance + epsilon",
              "Sigmoid\nenergy gate", "Multiply\noriginal tensor"],
             "The diagram follows the post-SPPF SimAM computation. The operation adds no trainable parameters.",
             "models/network.py")
    operator(archive, "fusion-flow", "Weighted feature concatenation",
             ["Aligned neck\ninputs", "Trainable scalar\nper input", "Softmax ×\ninput count",
              "Scale each\nfeature map", "Concatenate\non channels"],
             "The initial weights preserve ordinary concatenation. The scalar weights are shared across spatial locations.",
             "models/network.py")
    torch.set_num_threads(2)
    widths, grids = [], []
    for variant in VARIANTS:
        model = RoadModel(str(CONFIGS / f"{variant}.yaml"), verbose=False)
        detect = model.model[-1]
        widths.append(detect.cv3[0][0].conv.out_channels)
        grids.append([sum((size // int(stride)) ** 2 for stride in model.stride) for size in (160, 320, 640)])
    fig, axes = figure("Detection tower width and grid cells", "Actual instantiated graphs · no training required",
                       cols=2, size=(11, 5.1))
    positions = np.arange(len(VARIANTS))
    axes[0, 0].barh(positions, widths, color=BLUE)
    axes[0, 0].set(yticks=positions, yticklabels=VARIANTS, xlabel="Classification tower channels")
    axes[0, 0].invert_yaxis()
    for column, size in enumerate((160, 320, 640)):
        axes[0, 1].plot(positions, np.asarray(grids)[:, column], "o-", label=f"{size} px")
    axes[0, 1].set(ylabel="Total spatial cells", yscale="log", xticks=positions,
                   xticklabels=VARIANTS, title="Detection-scale geometry")
    axes[0, 1].tick_params(axis="x", labelrotation=48)
    axes[0, 1].legend()
    archive.save(fig, "head-width-and-cells", GROUP, "Detection tower width and grid cells",
                 "Width-matched configurations retain the baseline classification-tower width while adding the stride-4 grid.",
                 "configs/models", "models/network.py")
    model = YOLO(str(trained.path), task="detect").model
    layers = [layer for layer in model.model if isinstance(layer, WeightedConcat)]
    weights = torch.stack([layer.logits.detach().softmax(0).cpu() for layer in layers]).numpy()
    fig, ((ax,),) = figure("Learned fusion contributions", "Archived Czech proposed checkpoint")
    x = np.arange(len(layers))
    ax.bar(x, weights[:, 0], label="Input 1", color=BLUE)
    ax.bar(x, weights[:, 1], bottom=weights[:, 0], label="Input 2", color=TEAL)
    ax.axhline(.5, color=VIOLET, linestyle="--", label="Equal initial share")
    for index, value in enumerate(weights[:, 0]):
        ax.text(index, .25, f"{value:.4f}", color="white", ha="center")
        ax.text(index, .75, f"{weights[index, 1]:.4f}", color="white", ha="center")
    ax.set(xticks=x, xticklabels=[f"Layer {layer.i}" for layer in layers],
           ylabel="Normalized contribution", ylim=(0, 1.03))
    ax.legend(loc="upper right")
    archive.save(fig, "trained-fusion-weights", GROUP, "Learned fusion contributions",
                 "Normalized scalar shares recovered from the trained Czech proposed weights. These weights do not measure feature importance.",
                 f"checkpoint: {trained.key} · SHA-256 {trained.sha256}", model_result=True)
