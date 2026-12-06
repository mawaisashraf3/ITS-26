"""Inspect local model identity, evaluation coverage and the operator's default."""
import json

import streamlit as st

from inspection.registry import identify


def show_models(db, root, checkpoints, reports):
    if not checkpoints:
        st.info("There are no local road-damage weights to manage.")
        return
    current = db.default_checkpoint()
    if current and current not in checkpoints:
        st.info("The previously selected default is unavailable in this results directory.")
    key = st.selectbox("Inspect checkpoint", checkpoints, index=checkpoints.index(current) if current in checkpoints else 0)
    try:
        checkpoint = identify(root, key)
        st.write("Model variant", checkpoint.variant)
        st.write("File size in MiB", round(checkpoint.path.stat().st_size / 2 ** 20, 2))
        st.code(checkpoint.sha256, language=None)
        run = checkpoint.path.parent.parent
        provenance = run / "provenance.json"
        if key.startswith("runs/") and provenance.is_file():
            st.json(json.loads(provenance.read_text(encoding="utf-8")), expanded=False)
        if "weights_sha256" in reports:
            matches = reports[reports["weights_sha256"] == checkpoint.sha256]
            if not matches.empty:
                columns = ["evaluation_dataset", "split", "split_protocol", "map50", "map50_95", "gflops"]
                st.dataframe(matches.reindex(columns=columns), hide_index=True)
            else:
                st.info("No measured report matches these checkpoint bytes.")
        if st.button("Use as default for new inspections"):
            db.set_default_checkpoint(key)
            st.success("Saved the default checkpoint for new inspections.")
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(str(exc))
