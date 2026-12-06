"""Submit field images and video to the same service used by the batch CLI."""
from itertools import product
import logging

import streamlit as st
import torch

from inspection.domain import Options
from inspection.registry import identify
from inspection.service import inspect

LOGGER = logging.getLogger(__name__)


def show_inspection(db, results, checkpoints):
    if not checkpoints:
        st.info("No trained road-damage checkpoints are available. Run training or install a trusted checkpoint.")
        return
    st.caption("Use the review queue to confirm observations before acting. Published pilot checkpoints have zero held-out mAP.")
    chosen = db.default_checkpoint()
    default_models = [chosen] if chosen in checkpoints else list(checkpoints[:1])
    with st.form("inspection"):
        route = st.text_input("Route or site identifier", max_chars=160)
        files = st.file_uploader("Inspection media", type=["jpg", "jpeg", "png", "webp", "mp4", "mov", "avi", "mkv"],
                                 accept_multiple_files=True)
        models = st.multiselect("Checkpoints", checkpoints, default=default_models, max_selections=2)
        a, b, c = st.columns(3)
        confidence = a.slider("Minimum confidence", .001, 1.0, .25, .001)
        iou = b.slider("NMS IoU", .05, 1.0, .7, .05)
        size = c.selectbox("Inference resolution", [160, 320, 640, 960, 1024], index=2)
        device = st.selectbox("Inference device", ["cpu"] + [str(i) for i in range(torch.cuda.device_count())])
        stride = st.number_input("Process every Nth video frame", min_value=1, max_value=30, value=1)
        submitted = st.form_submit_button("Run inspection", type="primary")
    if not submitted:
        return
    if not files or not models or not route.strip():
        st.error("Provide a route, at least one media file and a checkpoint.")
        return
    if len(files) > 20:
        st.error("Submit at most 20 files per browser batch. The CLI supports larger batch lists.")
        return
    options = Options(confidence, iou, size, device, stride)
    rows, previews = [], {}
    bar = st.progress(0)
    for index, (upload, key) in enumerate(product(files, models)):
        try:
            checkpoint = identify(results, key)
            upload.seek(0)
            result = inspect(db, upload, upload.name, route, checkpoint, options)
            if result["kind"] == "image":
                previews.setdefault((upload.name, result["source_sha256"]), []).append(result)
            rows.append({"Media": upload.name, "Checkpoint": key, "Inspection": result["id"],
                         "Observations": sum(result["observations"].values()),
                         "Tracks": sum(result["tracks"].values())})
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"{upload.name}: {exc}")
        except Exception:
            LOGGER.exception("Inspection failed")
            st.error(f"{upload.name}: processing failed. Check the server log.")
        bar.progress((index + 1) / (len(files) * len(models)))
    if rows:
        st.dataframe(rows, hide_index=True)
        st.success("Completed inspections are available in the review queue.")


        if previews:
            st.subheader("Image previews")
            for (name, _), items in previews.items():
                st.caption(name)
                for column, result in zip(st.columns(len(items)), items):
                    path = db.artifact(result["id"], result["media"])
                    if path.stat().st_size <= 64 * 1024 * 1024:
                        column.image(str(path), caption=result["checkpoint"])
