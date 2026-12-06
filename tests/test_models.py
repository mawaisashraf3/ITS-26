import pytest
import torch
from ultralytics.nn.tasks import DetectionModel

from models.network import CONFIGS, VARIANTS, RoadModel, WeightedConcat

torch.set_num_threads(2)


@pytest.mark.parametrize("variant", VARIANTS)
def test_graph_and_gradients(variant):
    model = RoadModel(str(CONFIGS / f"{variant}.yaml"), verbose=False)
    assert model.stride.int().tolist() == ([4, 8, 16, 32] if variant.startswith(("p2", "proposed"))
                                            else [8, 16, 32])
    features = model(torch.randn(2, 3, 64, 64))
    assert len(features) == len(model.stride)
    sum(feature.square().mean() for feature in features).backward()
    fusions = [layer for layer in model.model if isinstance(layer, WeightedConcat)]
    assert bool(fusions) == (variant in {"fusion", "proposed", "proposed-matched"})
    assert all(layer.logits.grad is not None and torch.isfinite(layer.logits.grad).all()
               for layer in fusions)


def test_baseline_matches_upstream():
    baseline = RoadModel(str(CONFIGS / "baseline.yaml"), verbose=False)
    stock = DetectionModel("yolov8n.yaml", nc=4, verbose=False)
    assert {k: v.shape for k, v in baseline.state_dict().items()} == {
        k: v.shape for k, v in stock.state_dict().items()}


@pytest.mark.parametrize("variant", ["p2-matched", "proposed-matched"])
def test_matched_head_preserves_stock_tower_widths(variant):
    stock = RoadModel(str(CONFIGS / "baseline.yaml"), verbose=False).model[-1]
    candidate = RoadModel(str(CONFIGS / f"{variant}.yaml"), verbose=False).model[-1]
    for name in ("cv2", "cv3"):
        for original, retained in zip(getattr(stock, name), getattr(candidate, name)[1:]):
            assert [param.shape for param in original.parameters()] == [
                param.shape for param in retained.parameters()]
