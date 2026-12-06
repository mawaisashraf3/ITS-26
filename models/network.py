"""YOLOv8n graph variants with checkpoint-safe attention and fusion modules."""
from pathlib import Path

import torch
from torch import nn
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect import DetectionTrainer

from models.interventions import install

PILOT_VARIANTS = ("baseline", "p2", "attention", "fusion", "proposed")
GALLERY_VARIANTS = (*PILOT_VARIANTS, "p2-matched", "proposed-matched")
VARIANTS = (*GALLERY_VARIANTS, "yolov8s", "gam", "ema", "scconv", "gsconv", "slim-neck", "som", "maf", "wavelet")
CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "models"


class SimAM(nn.Module):
    """Parameter-free spatial saliency per channel, applied after SPPF."""
    def forward(self, tensor):
        squared = (tensor - tensor.mean(dim=(-2, -1), keepdim=True)).square()
        pixels = tensor.shape[-2] * tensor.shape[-1]
        variance = squared.sum(dim=(-2, -1), keepdim=True) / max(pixels - 1, 1)
        return tensor * (squared / (4 * (variance + 1e-4)) + .5).sigmoid()


class WeightedConcat(nn.Module):
    """Learn a positive relative contribution for each aligned feature input."""
    def __init__(self, count):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(count))

    def forward(self, tensors):
        weights = (len(tensors) * self.logits.softmax(dim=0)).to(tensors[0].dtype)
        return torch.cat([tensor * weight for tensor, weight in zip(tensors, weights)], dim=1)


class RoadModel(DetectionModel):
    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        attention = self.yaml.get("attention")
        if attention is not None:
            self.replace(attention, nn.Sequential(self.model[attention], SimAM()))
        for index in self.yaml.get("weighted_fusion", ()):
            self.replace(index, WeightedConcat(len(self.model[index].f)))
        install(self)

    def init_criterion(self):
        mode = self.yaml.get("loss_variant", "standard")
        if mode == "standard":
            return super().init_criterion()
        from models.objectives import ControlledDetectionLoss
        return ControlledDetectionLoss(self, mode)

    def forward(self, x, *args, **kwargs):
        use_bfloat = self.training and isinstance(x, dict) and self.yaml.get("research_precision") == "bf16"
        if use_bfloat:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return super().forward(x, *args, **kwargs)
        return super().forward(x, *args, **kwargs)

    def replace(self, index, module):
        previous = self.model[index]
        module.i, module.f = previous.i, previous.f
        module.type = type(module).__name__
        module.np = sum(parameter.numel() for parameter in module.parameters())
        self.model[index] = module


class RoadTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = RoadModel(cfg, nc=self.data["nc"], verbose=verbose)
        if weights is not None:
            model.load(weights)
        pretrained = getattr(self, "research_weights", None)
        if pretrained:
            from training.transfer import initialize
            self.initialization = initialize(model, pretrained)
        if getattr(self, "research_options", None):
            model.yaml.update(self.research_options)
        return model
