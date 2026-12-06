import json

from streamlit.testing.v1 import AppTest


def test_empty_dashboard(tmp_path, monkeypatch):
    monkeypatch.setenv("ITS26_RESULTS", str(tmp_path))
    monkeypatch.setenv("ITS26_INSPECTIONS", str(tmp_path / "store"))
    app = AppTest.from_file("application/app.py", default_timeout=30).run()
    assert not app.exception
    assert any("No trained road-damage checkpoints" in item.value for item in app.info)


def test_dashboard_displays_evaluated_run(tmp_path, monkeypatch):
    monkeypatch.setenv("ITS26_RESULTS", str(tmp_path))
    monkeypatch.setenv("ITS26_INSPECTIONS", str(tmp_path / "store"))
    report_dir = tmp_path / "reports" / "fixture"
    report_dir.mkdir(parents=True)
    (report_dir / "metrics.json").write_text(json.dumps({
        "training_dataset": "fixture", "evaluation_dataset": "fixture", "variant": "baseline",
        "seed": 26, "split": "test", "split_protocol": "provisional", "audit_sha256": "fixture",
        "imgsz": 160, "batch": 8, "device": "CPU", "precision": 0.0, "recall": 0.0,
        "f1_macro": 0.0, "map50": 0.0, "map50_95": 0.0, "end_to_end_fps": 1.0,
    }))
    app = AppTest.from_file("application/app.py", default_timeout=45).run()
    assert not app.exception
    assert any(item.label == "Completed reports" and item.value == "1" for item in app.metric)
    assert len(app.dataframe) == 1


def test_review_queue_renders_artifacts(tmp_path, monkeypatch):
    from inspection.database import Database, now

    monkeypatch.setenv("ITS26_RESULTS", str(tmp_path))
    monkeypatch.setenv("ITS26_INSPECTIONS", str(tmp_path / "store"))
    key = "a" * 32
    db = Database(tmp_path / "store")
    db.insert(dict(id=key, created=now(), route="R17", kind="image", checkpoint="fixture",
                   source_name="road.png", media="annotated.png", processed_frames=1, observations={}))
    from PIL import Image
    artifacts = db.root / "artifacts" / key
    artifacts.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(artifacts / "annotated.png")
    (artifacts / "observations.csv").write_text("frame,category\n")
    app = AppTest.from_file("application/app.py", default_timeout=45).run()
    assert not app.exception
    assert any(item.label == "Inspection record" for item in app.selectbox)
