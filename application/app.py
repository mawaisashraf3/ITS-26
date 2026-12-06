"""Streamlit dashboard for road-damage inference and measured research results."""
import hashlib
import json
from io import BytesIO
import os
from pathlib import Path
from threading import Lock

import cv2
from PIL import Image, ImageOps
import streamlit as st
import torch
from ultralytics import YOLO

from application.media import annotate_video, classify
from data.schema import CLASSES
from evaluation.compare import load_reports
from models.network import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("ITS26_RESULTS", ROOT / "results")).resolve()

st.set_page_config(page_title="Road Damage Lab", page_icon="🛣️", layout="wide")


@st.cache_resource
def detector(path, modified_ns, device):
    model = YOLO(path, task="detect")
    if tuple(model.names.values()) != CLASSES:
        raise ValueError("Checkpoint does not use the project road-damage classes.")
    return model, Lock()


def list_checkpoints():
    entries = {}
    for folder in (RESULTS / "runs", RESULTS / "weights"):
        for path in sorted(folder.rglob("*.pt")):
            if folder.name == "runs" and path.name != "best.pt":
                continue
            entries[path.relative_to(RESULTS).as_posix()] = path
    return entries


def render_image(model_name, predict, payload):
    with Image.open(BytesIO(payload)) as image:
        result = predict(ImageOps.exif_transpose(image).convert("RGB"))
    annotated = result.plot()
    ok, encoded = cv2.imencode(".png", annotated)
    if not ok:
        raise ValueError("Could not encode the annotated image.")
    st.subheader(model_name)
    st.image(annotated, channels="BGR", use_container_width=True)
    st.write(dict(classify(result)) or "No damage detected at this confidence.")
    st.download_button("Download PNG", encoded.tobytes(), "annotated.png",
                       "image/png", key=f"download-{model_name}")


st.title("Road Damage Lab")
st.caption("ITS-26 · Detection and experiment review")
checkpoints = list_checkpoints()
report_root = RESULTS / "reports"
reports = load_reports(report_root)
if reports.empty:
    report_root = RESULTS / "pilot"
    reports = load_reports(report_root)
dashboard, detection, comparisons = st.tabs(["Dashboard", "Image and video detection", "Experiment results"])
with dashboard:
    left, middle, right = st.columns(3)
    left.metric("Damage classes", len(CLASSES))
    middle.metric("Available checkpoints", len(checkpoints))
    right.metric("Completed reports", len(reports))
    if not reports.empty and reports["split_protocol"].eq("provisional").all():
        st.caption("Available evaluations are provisional pilot runs.")
    st.subheader("Model status")
    checkpoint_variants = set()
    for path in checkpoints.values():
        manifest = path.parent.parent / "provenance.json"
        if path.name == "best.pt" and manifest.is_file():
            checkpoint_variants.add(json.loads(manifest.read_text(encoding="utf-8")).get("variant"))
        elif path.stem in VARIANTS:
            checkpoint_variants.add(path.stem)
    for variant in VARIANTS:
        registered = bool(len(reports) and variant in reports["variant"].values)
        available = variant in checkpoint_variants
        st.write(f"**{variant.title()}** · {'Checkpoint available' if available else 'No local checkpoint'}"
                 f" · {'Evaluation report available' if registered else 'No evaluation report'}")
    st.subheader("Damage categories")
    st.write(" · ".join(name.replace("_", " ").capitalize() for name in CLASSES))
with detection:
    if not checkpoints:
        st.info("No trained road-damage checkpoints are available. Run training or install a trusted checkpoint.")
    else:
        mode = st.radio("Input", ["Image", "Video"], horizontal=True)
        choices = st.multiselect("Checkpoints to compare", checkpoints, default=[next(iter(checkpoints))],
                                 max_selections=2) if mode == "Image" else [
                                     st.selectbox("Checkpoint", checkpoints)]
        confidence, iou = st.columns(2)
        conf = confidence.slider("Minimum confidence", .001, 1.0, .25, .001)
        overlap = iou.slider("NMS IoU", .05, 1.0, .7, .05)
        device = st.selectbox("Inference device", ["0", "cpu"] if torch.cuda.is_available() else ["cpu"])
        size = st.selectbox("Inference resolution", [160, 320, 640, 960], index=2)
        suffixes = ["jpg", "jpeg", "png", "webp"] if mode == "Image" else ["mp4", "mov", "avi", "mkv"]
        upload = st.file_uploader(f"Upload {mode.lower()}", type=suffixes)
        if upload and choices:
            payload = upload.getvalue()
            key = (hashlib.sha256(payload).hexdigest(),
                   tuple((name, checkpoints[name].stat().st_mtime_ns) for name in choices),
                   conf, overlap, device, size)
            if mode == "Image":
                try:
                    for pane, name in zip(st.columns(len(choices)), choices):
                        with pane:
                            path = checkpoints[name]
                            model, lock = detector(str(path), path.stat().st_mtime_ns, device)
                            def predict(frame):
                                with lock:
                                    return model.predict(frame, conf=conf, iou=overlap, device=device,
                                                         imgsz=size, verbose=False)[0]
                            render_image(name, predict, payload)
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(str(exc))
            else:
                if st.button("Process video", type="primary"):
                    try:
                        path = checkpoints[choices[0]]
                        model, lock = detector(str(path), path.stat().st_mtime_ns, device)
                        def predict(frame):
                            with lock:
                                return model.predict(frame, conf=conf, iou=overlap, device=device,
                                                     imgsz=size, verbose=False)[0]
                        progress = st.progress(0.0, "Annotating frames")
                        st.session_state["video"] = (key, *annotate_video(
                            payload, Path(upload.name).suffix.lower(), predict, progress.progress))
                        progress.empty()
                    except (ValueError, RuntimeError, OSError) as exc:
                        st.error(str(exc))
                rendered = st.session_state.get("video")
                if rendered and rendered[0] == key:
                    st.video(rendered[1])
                    st.write("Detection counts across frames", rendered[2])
                    st.download_button("Download annotated MP4", rendered[1], "annotated.mp4", "video/mp4")
with comparisons:
    if reports.empty:
        st.info("No evaluation reports are available. Completed evaluations appear here.")
    else:
        protocol_fields = ["split_protocol", "split", "audit_sha256", "imgsz", "batch", "device"]
        protocol_fields += [key for key in ("epochs", "training_imgsz", "training_batch",
                                             "training_settings_sha256") if key in reports.columns]
        protocols = {index: (key, subset) for index, (key, subset) in
                     enumerate(reports.groupby(protocol_fields, dropna=False))}
        protocol = st.selectbox("Evaluation protocol", protocols,
                                format_func=lambda index: " · ".join(
                                    str(item)[:12] for item in protocols[index][0]))
        matched = protocols[protocol][1]
        comparison = matched.groupby(
            ["training_dataset", "evaluation_dataset", "variant"], as_index=False
        )["map50_95"].mean()
        comparison["Train → test"] = (comparison["training_dataset"] + " → "
                                       + comparison["evaluation_dataset"])
        st.bar_chart(comparison.pivot(index="Train → test", columns="variant", values="map50_95"),
                     x_label="Training → evaluation dataset", y_label="Mean mAP@50:95")
        target = st.selectbox("Evaluation dataset", sorted(matched["evaluation_dataset"].unique()))
        table = matched[matched["evaluation_dataset"] == target]
        columns = ["training_dataset", "evaluation_dataset", "variant", "seed", "split", "split_protocol",
                   "audit_sha256", "imgsz", "batch", "device", "precision", "recall", "f1_macro",
                   "map50", "map50_95", "end_to_end_fps"]
        st.dataframe(table[columns], hide_index=True)
        st.download_button("Download results CSV", table[columns].to_csv(index=False),
                           "road-damage-results.csv", "text/csv")
        report_name = st.selectbox("Run report", table["report"])
        report_path = report_root / report_name
        st.download_button("Download run JSON", report_path.read_bytes(), "metrics.json", "application/json")
        matrix = "confusion_matrix_normalized.png"
        if not (report_path.parent / matrix).is_file():
            matrix = "confusion_matrix.png"
        for filename in ("per_class.png", "PR_curve.png", "BoxPR_curve.png", matrix):
            figure = report_path.parent / filename
            if figure.is_file():
                st.image(str(figure), caption=figure.stem.replace("_", " "))
