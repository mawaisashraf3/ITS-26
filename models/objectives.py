"""Controlled loss interventions for Ultralytics 8.3.70 detection."""
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist, make_anchors

LOSSES = ("standard", "focal", "class-weighted", "mpdiou")


class FocalBCE(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        prob = logits.float().sigmoid()
        targets = targets.float()
        difficulty = targets * (1 - prob) + (1 - targets) * prob
        return F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none") * difficulty.pow(self.gamma)


class ClassWeightedBCE(nn.Module):
    """Apply a class factor to the positive BCE term of the soft target."""
    def __init__(self, weights):
        super().__init__()
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float32))

    def forward(self, logits, targets):
        return F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none",
                                                  pos_weight=self.weights.to(logits.device))


def point_distance_iou(predicted, target, diagonal_squared):
    predicted, target = predicted.float(), target.float()
    distances = (predicted - target).square().sum(-1, keepdim=True)
    return bbox_iou(predicted, target, xywh=False) - distances / diagonal_squared


class MPDBoxLoss(BboxLoss):
    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        diagonal = self.anchor_diagonal.expand(fg_mask.shape[0], -1, -1)[fg_mask]
        similarity = point_distance_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], diagonal)
        regression = ((1.0 - similarity) * weight).sum() / target_scores_sum
        if self.dfl_loss is None:
            return regression, pred_dist.new_zeros(())
        target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
        dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask])
        return regression, (dfl * weight).sum() / target_scores_sum


class ControlledDetectionLoss(v8DetectionLoss):
    def __init__(self, model, mode):
        super().__init__(model)
        self.mode = mode
        if mode == "focal":
            self.bce = FocalBCE()
        elif mode == "class-weighted":
            weights = model.yaml.get("classification_weights")
            if weights is None:
                raise ValueError("Class-weighted BCE requires training-only class counts.")
            self.bce = ClassWeightedBCE(weights)
        elif mode == "mpdiou":
            self.bbox_loss = MPDBoxLoss(self.reg_max).to(self.device)

    def __call__(self, preds, batch):
        if self.mode == "mpdiou":
            features = preds[1] if isinstance(preds, tuple) else preds
            _, strides = make_anchors(features, self.stride, .5)
            height, width = features[0].shape[-2:]
            diagonal = ((height ** 2 + width ** 2) * self.stride[0].float().square()) / strides.float().square()
            self.bbox_loss.anchor_diagonal = diagonal.unsqueeze(0)
        return super().__call__(preds, batch)
