from pathlib import Path

import pytest
import torch
from ultralytics.cfg import get_cfg

from data.schema import mapping_for, source_membership
from evaluation.area_ap import small_ap
from experiments.research import commands
from inspection.domain import Detection
from models.network import CONFIGS, RoadModel
from models.objectives import point_distance_iou
from models.optional import HaarFeature
from training.telemetry import expected_iterations
from training.transfer import initialize

torch.set_num_threads(2)


@pytest.mark.parametrize("mode", ["standard", "focal", "mpdiou", "class-weighted"])
def test_detection_loss_updates(mode):
    model = RoadModel(str(CONFIGS / "baseline.yaml"), verbose=False).train()
    model.args = get_cfg()
    model.yaml["loss_variant"] = mode
    model.yaml["classification_weights"] = [1., 1., 2., 1.]
    batch = {"img": torch.rand(2, 3, 64, 64), "batch_idx": torch.tensor([0., 1.]),
             "cls": torch.tensor([[0.], [2.]]),
             "bboxes": torch.tensor([[.4, .4, .25, .25], [.6, .6, .2, .2]])}
    loss, terms = model(batch)
    assert torch.isfinite(terms).all()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_identical_boxes_have_unit_mpdiou():
    corners = torch.tensor([[0., 0., 4., 3.]])
    assert point_distance_iou(corners, corners, torch.tensor([[25.]])).item() == pytest.approx(1.)


def test_haar_is_identity_at_unit_gains_for_odd_edges():
    feature = torch.randn(2, 4, 13, 15)
    torch.testing.assert_close(HaarFeature(4)(feature), feature)


def test_ap_small_ignores_large_annotations_and_unmatched_large_detections():
    small = (.1, .1, .2, .2)
    large = (.5, .5, .9, .9)
    tagged = [("pothole", small, None), ("pothole", large, None)]
    found = [Detection("pothole", .9, large), Detection("pothole", .5, small)]
    result = small_ap([(100, 100, tagged, found)])
    assert result["ap50_95"] == pytest.approx(1.0)
    assert result["support_by_class"]["pothole"] == 1
    assert result["per_class"]["alligator_crack"] is None
    assert small_ap([(100, 100, [], found)])["ap50_95"] is None


def test_transfer_uses_matched_input_and_skips_p2_target_branch(tmp_path):
    source = RoadModel(str(CONFIGS / "baseline.yaml"), nc=80, verbose=False)
    source.model[0].conv.weight.data.fill_(.17)
    source.model[9].cv2.conv.weight.data.fill_(.29)
    path = tmp_path / "source.pt"
    torch.save({"model": source}, path)
    target = RoadModel(str(CONFIGS / "proposed-matched.yaml"), verbose=False)
    record = initialize(target, path)
    assert record["loaded_tensors"] > 100 and len(record["sha256"]) == 64
    assert target.model[0].conv.weight.flatten()[0].item() == pytest.approx(.17)
    assert target.model[9][0].cv2.conv.weight.flatten()[0].item() == pytest.approx(.29)
    assert target.model[-1].nc == 4


def test_release_membership_and_iteration_rounding():
    assert mapping_for("rdd2022-czech")["D40"] == 3
    assert source_membership("rdd2022-czech", "rdd2022-balanced")
    assert not source_membership("rdd2022-india", "rdd2022-czech")
    assert expected_iterations(30708, 16, 100)["iterations_per_epoch"] == 1920
    assert expected_iterations(30708, 32)["iterations_per_epoch"] == 960


def test_core_plan_preserves_three_seed_control():
    import yaml
    plan = commands(yaml.safe_load(Path("configs/research-plan.yaml").read_text()), "core",
                    Path("dataset"), Path("output"), "cpu")
    chosen = next(row["command"] for row in plan if row["name"] == "integrated")
    i = chosen.index("--seeds")
    assert chosen[i + 1:i + 4] == ["42", "43", "44"]
