# Local road inspection workspace

Use the inspection workspace to process a survey folder or a road video, review detector output and produce a portable record for a human reviewer. The existing research dashboard remains available in the same application. The published checkpoints are experimental. See the [pilot evidence](CRITICAL_ANALYSIS.md) before using them for an operational decision.

## Process and review a survey

Start Streamlit from the repository root with `python -m streamlit run application/app.py`. In **New inspection**, enter a route or site identifier, add media, and select one trusted checkpoint or two for image comparison. Review completed items in **Review queue**. Each item exposes the annotated media, its content hashes, inference settings, category counts and review revisions. Select a disposition, enter a reviewer name and leave a note. Download the review JSON or the inspection bundle.

The command line uses the same service and store. Its commands work in Bash and PowerShell from the repository root. Replace the example survey path and inspection ID as needed.

```sh
python -m inspection.cli models
python -m inspection.cli run survey/ --route Route-17 --checkpoint runs/rdd2022-proposed-s26/weights/best.pt --image-size 160 --stride 2
python -m inspection.cli queue --status pending --route Route-17
python -m inspection.cli show INSPECTION_ID
python -m inspection.cli review INSPECTION_ID --revision 0 --status reviewed --reviewer Inspector --note "Reviewed the overlay against the survey video."
python -m inspection.cli export INSPECTION_ID inspection.zip
```

A batch accepts multiple files or directories, isolates failures, and prints a JSON receipt containing completed inspection IDs and errors. Its exit status is nonzero if any input failed. Use `--store` and `--results` before the CLI subcommand to select alternate roots. Both interfaces also accept `ITS26_INSPECTIONS` and `ITS26_RESULTS`. The default local store is `.inspections/`.

## Data flow and operational boundaries

1. The checkpoint registry restricts selection to trusted local model folders and computes an SHA-256 for the precise artifact. The in-process cache keys on checkpoint bytes and device. PyTorch checkpoints can contain pickle objects. Register only files you trust.
2. The service validates the media extension and spools a byte-limited copy with a source digest. Images and video are decoded under pixel limits. A single job accepts up to 200 MiB of input, 16 million pixels per frame, and 18,000 decoded video frames by default. Browser batches cap at 20 inputs and use a 64 MiB browser export threshold. The CLI handles large bundles as file streams.
3. Detections use source-normalized XYXY coordinates. The service writes CSV rows incrementally while rendering an overlay. The CSV includes source frame index, nominal seconds, track ID, category, and confidence. Fixed-rate MP4 output uses the original nominal FPS divided by frame stride, with no audio. The track IDs are local to one job. They approximate repeated sightings and can drift when a camera moves or cuts.
4. The service publishes completed artifacts and then inserts the index row. Ordinary exceptions leave no completed row or partial export. An abrupt OS or process failure can leave an unindexed staging or artifact directory, which can be inspected offline after stopping the app. The source upload is discarded once processing ends. The output includes an annotated copy that may retain identifiable vehicle or road imagery.
5. The review queue uses a transaction and an optimistic revision check. A note and disposition are committed together. Reviewer names are entered by local operators and the log is application-level history. Use a private local drive, back up both the SQLite store and its artifact directory together while the app is stopped, and apply your organization's access and retention policies.

Processing runs synchronously within each CLI or browser request. The bundled store and Streamlit interface are for a local operator or a trusted shared workstation. A hosted multi-tenant deployment would need real authentication, per-user authorization, managed retention, worker isolation, and durable job scheduling.

## Module map

| Component | Responsibility |
| --- | --- |
| `inspection/domain.py`, `inspection/geometry.py`, `inspection/tracking.py` | Validated settings, normalized boxes, deterministic video association |
| `inspection/registry.py`, `inspection/detector.py` | Trusted checkpoint discovery, hashing, cached predictor adapter |
| `inspection/inputs.py`, `inspection/frames.py`, `inspection/render.py`, `inspection/encoding.py` | Byte limits, decoding, rendering and streaming export |
| `inspection/service.py`, `inspection/database.py`, `inspection/observations.py`, `inspection/reporting.py` | Job lifecycle, indexing, review revisions, observation CSV and portable ZIP bundles |
| `application/`, `inspection/cli.py` | Streamlit and batch entry points |
| `evaluation/`, `data/`, `models/`, `training/`, `experiments/` | Diagnostics, preflight verification, model definitions, fitting and evaluation |
