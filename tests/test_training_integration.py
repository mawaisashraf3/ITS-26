import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from data.prepare import prepare
from evaluation.evaluate import evaluate
from test_dataset import make_source


@pytest.mark.parametrize("variant", ["baseline", "proposed"])
def test_train_checkpoint_evaluate(tmp_path, variant):
    torch.set_num_threads(2)
    raw = make_source(tmp_path / "source")
    destination = tmp_path / "prepared"
    prepare({"rdd2022": raw}, destination, allow_provisional=True)
    data = destination / "rdd2022.yaml"
    runs = tmp_path / "runs"
    root = Path(__file__).resolve().parents[1]
    settings = tmp_path / "settings.yaml"
    settings.write_text("amp: false\nmosaic: 0.0\nworkers: 0\noptimizer: SGD\n", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "training.train", "--variant", variant,
                    "--data", str(data), "--project", str(runs), "--name", variant,
                    "--settings", str(settings), "--device", "cpu", "--imgsz", "64",
                    "--batch", "4", "--epochs", "1"], cwd=root, check=True, timeout=240)
    out = tmp_path / "report"
    report = evaluate(runs / variant / "weights/best.pt", data, out, imgsz=64, batch=4,
                      benchmark_frames=1)
    assert report["images"] > 0 and report["shared_train_eval_audit"]
    assert report["variant"] == variant
    assert report["end_to_end_mean_ms"] > 0
    assert json.loads((out / "metrics.json").read_text())["split_protocol"] == "provisional"
