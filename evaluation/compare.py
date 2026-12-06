"""Aggregate completed reports and chart comparisons without filling missing runs."""
import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLUMNS = ["training_dataset", "evaluation_dataset", "variant", "split", "split_protocol",
           "audit_sha256", "imgsz", "batch", "device"]


def load_reports(folder):
    rows = []
    for path in sorted(folder.rglob("metrics.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logging.getLogger(__name__).warning("Skipping unreadable evaluation report %s", path)
            continue
        if not isinstance(report, dict):
            continue
        if set(COLUMNS + ["map50_95", "map50"]).issubset(report):
            if "ap_small" not in report and isinstance(report.get("small_object_ap"), dict):
                report["ap_small"] = report["small_object_ap"].get("ap50_95")
            rows.append({**report, "report": str(path.relative_to(folder))})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = load_reports(args.reports)
    if table.empty:
        parser.error("No completed metrics.json reports")
    args.output.mkdir(parents=True, exist_ok=False)
    table.drop(columns=["per_class", "validation_ms_per_image"], errors="ignore").to_csv(
        args.output / "runs.csv", index=False)
    protocols = ["split", "split_protocol", "audit_sha256", "imgsz", "batch", "device"]
    protocols += [key for key in ("epochs", "training_imgsz", "training_batch",
                                   "training_settings_sha256", "loss_variant", "precision_mode", "initialization_sha256") if key in table.columns]
    groups = ["training_dataset", "evaluation_dataset", "variant", *protocols]
    if "transfer_excluded_source" in table.columns:
        groups.append("transfer_excluded_source")
    if "weights_sha256" in table.columns:
        table = table.drop_duplicates(subset=["weights_sha256", *groups])
    metrics = ["map50_95", "map50", "precision", "recall", "f1_macro", "ap_small", "gflops", "end_to_end_fps"]
    metrics = [metric for metric in metrics if metric in table.columns]
    grouped = table.groupby(groups, dropna=False, sort=True)[metrics].agg(["count", "mean", "std"])
    grouped.columns = ["_".join(field) for field in grouped.columns]
    grouped.to_csv(args.output / "comparison.csv")
    for index, (_, subset) in enumerate(grouped.reset_index().groupby(protocols, dropna=False)):
        subset = subset.copy()
        subset["label"] = (subset["training_dataset"] + " → " + subset["evaluation_dataset"]
                           + " · " + subset["variant"])
        if "transfer_excluded_source" in subset:
            subset.loc[subset["transfer_excluded_source"].notna(), "label"] += " (transfer)"
        charts = [("map50_95", "mAP@50:95", (0, 1))]
        if "end_to_end_fps_mean" in subset and subset["end_to_end_fps_mean"].notna().any():
            charts.append(("end_to_end_fps", "End-to-end FPS", None))
        fig, axes = plt.subplots(1, len(charts), sharey=True,
                                 figsize=(6 + 4 * len(charts), max(3, .31 * len(subset))))
        for ax, (metric, label, limits) in zip(fig.axes, charts):
            ax.barh(subset["label"], subset[f"{metric}_mean"],
                    xerr=subset[f"{metric}_std"].fillna(0), color="#147D72")
            xlabel = f"{label} (mean ± sample SD)" if subset[f"{metric}_count"].max() > 1 else label
            ax.set(xlim=limits, xlabel=xlabel)
            if subset[f"{metric}_mean"].notna().all() and subset[f"{metric}_mean"].eq(0).all():
                ax.text(.5, .5, "All measured values were zero", transform=ax.transAxes,
                        ha="center", va="center", color="#3E5864")
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
        fig.suptitle(f"{subset.iloc[0]['split'].title()} · {subset.iloc[0]['split_protocol']} protocol")
        fig.tight_layout()
        fig.savefig(args.output / f"comparison-{index + 1}.png", dpi=125)
        plt.close(fig)


if __name__ == "__main__":
    main()
