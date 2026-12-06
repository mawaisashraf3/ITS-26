"""Shared plotting defaults and colors for compact, legible figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#255F91"
TEAL = "#147D72"
AMBER = "#BD6D33"
VIOLET = "#785387"
PALETTE = (BLUE, TEAL, AMBER, VIOLET, "#4D7480", "#A95058", "#576D45")
SHORT = ("D00", "D10", "D20", "D40")


def figure(title, subtitle, *, rows=1, cols=1, size=(9, 4.4)):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False, layout="constrained")
    fig.suptitle(title + "\n" + subtitle, fontsize=14, fontweight="semibold", x=.03, ha="left")
    return fig, axes


def styling():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                         "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#283F51", "text.color": "#142B3A",
                         "axes.grid": True, "grid.alpha": .17, "axes.axisbelow": True,
                         "figure.facecolor": "#F8FBFC", "axes.facecolor": "#FFFFFF",
                         "savefig.facecolor": "#F8FBFC", "legend.frameon": False})
