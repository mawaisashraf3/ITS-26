"""Expose threshold replay evidence alongside formal experiment reports."""
import json

import streamlit as st


def show_diagnostics(root):
    reports = {}
    for path in sorted(root.glob("*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(report, dict) and isinstance(report.get("operating_points"), list):
                reports[path.stem] = report
        except (ValueError, OSError):
            continue
    if not reports:
        return
    st.subheader("Checkpoint diagnostics")
    selected = st.selectbox("Threshold replay", list(reports))
    report = reports[selected]
    st.caption(f'{report["images"]} images · {report["split"]} split · {report["image_size"]} px')
    rows = [{key: value for key, value in row.items() if key != "recall_by_size"}
            for row in report["operating_points"]]
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.write("Ground-truth support by projected box size", report["support_by_size"])
    st.download_button("Download diagnostic JSON", json.dumps(report, indent=2),
                       f"{selected}.json", "application/json")
