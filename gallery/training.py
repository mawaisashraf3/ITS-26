"""Plot actual epoch logs without interpolating or inventing missing epochs."""
from gallery.style import AMBER, BLUE, TEAL, figure

GROUP = "Training and validation"


def run_figures(archive, runs):
    for name, run in runs.items():
        cfg = run.provenance
        subtitle = f"{cfg['dataset']} · {cfg['training_imgsz']} px · {cfg['epochs']} logged epochs · seed {cfg['seed']}"
        title = name.replace("320-", "320 px · ", 1) if name.startswith("320-") else name
        fig, axes = figure(title, subtitle, rows=2, cols=3, size=(9, 5.2))
        table, epoch = run.table, run.table["epoch"]
        for ax, loss in zip(axes[0], ("box", "cls", "dfl")):
            for split, color in (("train", BLUE), ("val", TEAL)):
                ax.plot(epoch, table[f"{split}/{loss}_loss"], marker="o", ms=3, lw=1.5, color=color, label=split)
            ax.set_title(f"{loss.upper()} loss")
            ax.legend(loc="best", fontsize=8)
        for key, label, color in (("metrics/mAP50(B)", "mAP@50", BLUE),
                                  ("metrics/mAP50-95(B)", "mAP@50:95", AMBER)):
            axes[1, 0].plot(epoch, table[key], ".-", label=label, color=color)
        axes[1, 0].set_title("Validation average precision")
        axes[1, 0].legend(loc="best", fontsize=8)
        axes[1, 1].plot(epoch, table["lr/pg0"], ".-", color=TEAL)
        axes[1, 1].set_title("Learning rate · group 0")
        axes[1, 2].plot(epoch, table["time"], ".-", color=AMBER)
        axes[1, 2].set(title="Cumulative run time", ylabel="Seconds")
        for ax in axes[1]:
            ax.set_xlabel("Epoch")
        if len(epoch) <= 6:
            for ax in axes.flat:
                ax.set_xticks(epoch)
        peak = table["metrics/mAP50(B)"].max()
        caption = (f"Measured epoch-level losses, validation AP, learning rate, and elapsed time for the "
                   f"{cfg['variant']} run on {cfg['dataset']}. Peak validation mAP@50 was {peak:.4f}.")
        archive.save(fig, name, GROUP, f"Training history · {title}", caption, run.evidence)
