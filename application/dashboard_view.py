"""Summarize local model and benchmark availability."""
import json
import streamlit as st
from data.schema import CLASSES

from models.network import VARIANTS


def show_dashboard(checkpoints, reports, results):
    left, middle, right = st.columns(3)
    left.metric("Damage classes", len(CLASSES))
    middle.metric("Available checkpoints", len(checkpoints))
    right.metric("Completed reports", len(reports))
    if not reports.empty and reports["split_protocol"].eq("provisional").all():
        st.caption("Available evaluations are provisional pilot runs.")
    st.subheader("Model status")
    checkpoint_variants = set()
    for key in checkpoints:
        path = results / key
        manifest = path.parent.parent / "provenance.json"
        if key.startswith("runs/") and manifest.is_file():
            try:
                checkpoint_variants.add(json.loads(manifest.read_text(encoding="utf-8")).get("variant"))
            except (OSError, ValueError, AttributeError):
                continue
        else:
            checkpoint_variants.add(path.stem)
    for variant in VARIANTS:
        registered = bool(len(reports) and variant in reports["variant"].values)
        available = variant in checkpoint_variants
        st.write(f"**{variant.title()}** · {'Checkpoint available' if available else 'No local checkpoint'}"
                 f" · {'Evaluation report available' if registered else 'No evaluation report'}")
    st.subheader("Damage categories")
    st.write(" · ".join(name.replace("_", " ").capitalize() for name in CLASSES))
