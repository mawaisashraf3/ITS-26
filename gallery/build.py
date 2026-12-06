"""Generate the captioned ITS-26 figure gallery from completed runs and local media."""
import argparse
import json
from pathlib import Path
import shutil

from gallery import architecture, comparisons, datasets, diagnostics, qualitative, robustness, training
from gallery.archive import Archive, markdown
from gallery.inputs import ROOT, checkpoint, heldout, load_runs, read_json, reports
from gallery.replay import replay
from gallery.staging import staging
from gallery.style import styling

START = "<!-- ITS26_GALLERY_START -->"
END = "<!-- ITS26_GALLERY_END -->"
REPLAY_RUNS = (
    ("rdd2022-baseline-s26", "rdd2022"),
    ("rdd2022-proposed-s26", "rdd2022"),
    ("uav-pdd2023-baseline-extended-s26", "uav-pdd2023"),
    ("uav-pdd2023-proposed-extended-s26", "uav-pdd2023"),
    ("uav-pdd2023-proposed-dense-s26", "uav-pdd2023"),
)


def build(out, prepared, balanced, run_root, pilot_archive, fresh, minimum_model=0):
    out = out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    styling()
    runs = load_runs(pilot_archive, fresh)
    metrics = reports(pilot_archive, fresh)
    inventories = {name: heldout(prepared, name) for name in ("rdd2022", "uav-pdd2023")}
    if any(not codes for codes in inventories.values()):
        raise ValueError("Both held-out dataset inventories are required.")
    sources = {f"{index:07d}": row for index, row in enumerate(read_json(prepared / "audit.json")["records"])}
    with staging(out.parent) as stage:
        archive = Archive(stage)
        print("Rendering architecture", flush=True)
        architecture.figures(archive, checkpoint(run_root, "rdd2022-proposed-s26"))
        print("Rendering training logs, comparisons and audited data", flush=True)
        training.run_figures(archive, runs)
        comparisons.figures(archive, metrics, runs)
        robustness.fit_gaps(archive, runs)
        robustness.fresh_trajectory(archive, runs)
        datasets.figures(archive, prepared, balanced)
        print("Replaying held-out checkpoints", flush=True)
        measured = [replay(checkpoint(run_root, model), inventories[data]) for model, data in REPLAY_RUNS]
        diagnostics.figures(archive, measured[-1], measured[2])
        robustness.replay_figures(archive, measured)
        print("Rendering overlays and Grad-CAM", flush=True)
        qualitative.figures(archive, measured, sources)
        if fresh:
            controls = [replay(checkpoint(fresh / "runs", f"uav-pdd2023-{variant}-s26"),
                               inventories["uav-pdd2023"], image_size=320)
                        for variant in ("baseline", "p2-matched", "proposed-matched")]
            qualitative.matched_320_comparison(archive, controls, sources)
        result = archive.complete(minimum_model=minimum_model)
        stage.rename(out)
    return result


def archive_fresh(source, destination):
    """Copy log and metric evidence without media mosaics or model binaries."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with staging(destination.parent) as root:
        for mode, target, filenames in (("runs", "training", ("results.csv", "provenance.json")),
                                         ("reports", "reports", ("metrics.json",))):
            for folder in sorted((source / mode).iterdir()):
                if not all((folder / file).is_file() for file in filenames):
                    raise ValueError(f"Incomplete evidence folder: {folder}")
                out = root / target / folder.name
                out.mkdir(parents=True)
                for file in filenames:
                    shutil.copyfile(folder / file, out / file)
        summary = [
            "# Matched 320-pixel UAV ablations", "",
            "Fresh CPU runs, six epochs from scratch, seed 26, and one common provisional UAV test view.", "",
            "| Variant | Precision | Recall | mAP@50 | mAP@50:95 | Fused parameters |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for path in sorted((root / "reports").glob("*/metrics.json")):
            row = read_json(path)
            summary.append(f"| [{row['variant']}](reports/{path.parent.name}/metrics.json) | "
                           f"{row['precision']:.4f} | {row['recall']:.4f} | {row['map50']:.4f} | "
                           f"{row['map50_95']:.4f} | {row['parameters']:,} |")
        summary.extend(["", "See the [figure guide](../../docs/FIGURE_GALLERY.md) for the shared protocol.", ""])
        (root / "README.md").write_bytes("\n".join(summary).encode("utf-8"))
        root.rename(destination)


def embed(readme, manifest, prefix):
    text = readme.read_text(encoding="utf-8")
    replacement = START + "\n\n" + markdown(manifest, prefix=prefix, collapse=True) + "\n" + END
    if START in text or END in text:
        before, marker, rest = text.partition(START)
        _, close, after = rest.partition(END)
        if not marker or not close:
            raise ValueError("Invalid gallery markers in README.")
        text = before + replacement + after
    else:
        text = text.rstrip() + "\n\n" + replacement + "\n"
    readme.write_bytes(text.encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--balanced", type=Path)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--pilot", type=Path, default=ROOT / "results/pilot")
    parser.add_argument("--fresh", type=Path, help="Fresh matrix root with runs/ and reports/.")
    parser.add_argument("--archive-fresh", type=Path, help="Publish fresh log and metric evidence to this directory.")
    parser.add_argument("--embed-readme", type=Path)
    parser.add_argument("--require-model-results", type=int, default=0)
    args = parser.parse_args()
    if args.archive_fresh and not args.fresh:
        parser.error("--archive-fresh requires --fresh")
    result = build(args.output, args.prepared, args.balanced, args.runs, args.pilot, args.fresh, args.require_model_results)
    if args.archive_fresh:
        archive_fresh(args.fresh, args.archive_fresh)
    if args.embed_readme:
        prefix = args.output.resolve().relative_to(args.embed_readme.resolve().parent).as_posix() + "/"
        embed(args.embed_readme, result, prefix)
    print(json.dumps({"total": result["total"], "model_results": result["model_results"], "groups": result["groups"]}, indent=2))


if __name__ == "__main__":
    main()
