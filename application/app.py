"""Compose the Road Damage Lab inspection and research workspaces."""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from application.dashboard_view import show_dashboard
from application.diagnostic_view import show_diagnostics
from application.inspection_view import show_inspection
from application.model_admin import show_models
from application.research_view import show_research
from application.review_view import show_review
from evaluation.compare import load_reports
from inspection.database import Database
from inspection.registry import discover

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("ITS26_RESULTS", ROOT / "results")).resolve()
STORE = Path(os.environ.get("ITS26_INSPECTIONS", ROOT / ".inspections")).resolve()

st.set_page_config(page_title="Road Damage Lab", page_icon="🛣️", layout="wide")
st.title("Road Damage Lab")
checkpoints = tuple(discover(RESULTS))
report_root = RESULTS / "reports"
reports = load_reports(report_root)
if reports.empty:
    report_root = RESULTS / "pilot"
    reports = load_reports(report_root)
updates = load_reports(RESULTS / "research-update" / "reports")
if not updates.empty:
    reports = pd.concat((reports.assign(report=reports["report"].map(
        lambda path: str(report_root.relative_to(RESULTS) / path))) if not reports.empty else reports,
        updates.assign(report=updates["report"].map(lambda path: str(Path("research-update/reports") / path)))),
        ignore_index=True)
    report_root = RESULTS
dashboard, detection, review, research, models = st.tabs(
    ["Dashboard", "New inspection", "Review queue", "Experiment results", "Checkpoints"])
with dashboard:
    show_dashboard(checkpoints, reports, RESULTS)
with detection:
    db = Database(STORE)
    show_inspection(db, RESULTS, checkpoints)
with review:
    show_review(db)
with research:
    show_research(reports, report_root)
    show_diagnostics(RESULTS / "diagnostics")

with models:
    show_models(db, RESULTS, checkpoints, reports)
