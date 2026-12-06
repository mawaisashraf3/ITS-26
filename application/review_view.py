"""Browse completed jobs, record a human disposition and download artifacts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from inspection.database import ReviewConflict, STATES
from inspection.reporting import write_bundle

MAX_BROWSER_BYTES = 64 * 1024 * 1024


def show_review(db):
    a, b, c = st.columns(3)
    status = a.selectbox("Review status", ("all", *STATES))
    route = b.text_input("Filter by exact route")
    page = c.number_input("Page", min_value=1, value=1, step=1)
    rows = db.queue(status=None if status == "all" else status, route=route.strip() or None,
                    limit=25, offset=(page - 1) * 25)
    if not rows:
        st.info("No inspections on this page.")
        return
    labels = {row["id"]: f'{row["route"]} · {row["created"]} · {row["status"]} · {row["id"][:8]}'
              for row in rows}
    key = st.selectbox("Inspection record", labels, format_func=labels.get)
    record = db.get(key)
    st.caption(f'{record["source_name"]} · {record["checkpoint"]} · {record["processed_frames"]} processed frames')
    st.write("Observations by class", record["observations"])
    if record["kind"] == "video":
        st.write("Estimated tracks by class", record["tracks"])
    st.caption("A human reviewer determines whether to act on an observation.")
    try:
        image = db.artifact(key, record["media"])
        rows_path = db.artifact(key, "observations.csv")
        if image.stat().st_size <= MAX_BROWSER_BYTES:
            (st.image if record["kind"] == "image" else st.video)(str(image))
        if image.stat().st_size + rows_path.stat().st_size <= MAX_BROWSER_BYTES:
            with TemporaryDirectory() as folder:
                path = Path(folder) / "inspection.zip"
                write_bundle(db, key, path)
                with path.open("rb") as bundle:
                    st.download_button("Download inspection bundle", bundle, f"{key}.zip", "application/zip")
        else:
            st.info("This bundle exceeds the browser download limit. Use the CLI export command.")
    except (OSError, ValueError) as exc:
        st.warning(f"Artifact unavailable: {exc}")
    st.download_button("Download review and provenance JSON", json.dumps(record, indent=2),
                       f"{key}.json", "application/json")
    if record["reviews"]:
        st.dataframe(record["reviews"], hide_index=True)
    with st.form(f"review-{key}-{record['revision']}"):
        disposition = st.selectbox("Disposition", STATES, index=STATES.index(record["status"]))
        reviewer = st.text_input("Reviewer name", max_chars=120)
        note = st.text_area("Review note", max_chars=4000)
        if st.form_submit_button("Save review"):
            try:
                db.review(key, record["revision"], disposition, reviewer, note)
                st.rerun()
            except (ReviewConflict, ValueError) as exc:
                st.error(str(exc))
