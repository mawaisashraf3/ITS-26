from streamlit.testing.v1 import AppTest


def test_empty_dashboard(tmp_path, monkeypatch):
    monkeypatch.setenv("ITS26_RESULTS", str(tmp_path))
    app = AppTest.from_file("application/app.py", default_timeout=30).run()
    assert not app.exception
    assert any("No trained road-damage checkpoints" in item.value for item in app.info)
