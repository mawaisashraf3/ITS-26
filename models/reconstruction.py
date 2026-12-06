"""Spatial and channel reconstruction for the C2f bottleneck ablation."""
import torch
from torch import nn


class SpatialReconstruction(nn.Module):
    def __init__(self, channels):
        super().__init__()
        groups = next(g for g in range(min(channels // 2, 8), 0, -1) if channels % g == 0)
        self.norm = nn.GroupNorm(groups, channels)

    def forward(self, x):
        normalized = self.norm(x)
        gamma = self.norm.weight
        importance = gamma / gamma.abs().sum().clamp_min(1e-6)
        gates = (normalized * importance.reshape(1, -1, 1, 1)).sigmoid()
        upper = x * torch.where(gates >= .5, 1., gates)
        lower = x * torch.where(gates >= .5, 0., gates)
        a, b = upper.chunk(2, dim=1)
        c, d = lower.chunk(2, dim=1)
        return torch.cat((a + d, b + c), dim=1)


class ChannelReconstruction(nn.Module):
    def __init__(self, channels):
        super().__init__()
        half = channels // 2
        squeeze = max(1, half // 2)
        groups = 2 if squeeze % 2 == 0 else 1
        self.squeeze_top = nn.Conv2d(half, squeeze, 1, bias=False)
        self.squeeze_bottom = nn.Conv2d(half, squeeze, 1, bias=False)
        self.grouped = nn.Conv2d(squeeze, channels, 3, padding=1, groups=groups, bias=False)
        self.point = nn.Conv2d(squeeze, channels, 1, bias=False)
        self.expand = nn.Conv2d(squeeze, channels - squeeze, 1, bias=False)

    def forward(self, x):
        top, bottom = x.chunk(2, dim=1)
        top = self.squeeze_top(top)
        bottom = self.squeeze_bottom(bottom)
        features = torch.cat((self.grouped(top) + self.point(top),
                              torch.cat((self.expand(bottom), bottom), dim=1)), dim=1)
        weights = features.mean(dim=(2, 3), keepdim=True).float().softmax(dim=1).to(features.dtype)
        first, second = (features * weights).chunk(2, dim=1)
        return first + second


class SCConv(nn.Sequential):
    """Replace the shape-preserving second convolution inside a C2f bottleneck."""
    def __init__(self, channels):
        if channels < 4 or channels % 2:
            raise ValueError("SCConv requires an even width of at least four channels.")
        super().__init__(SpatialReconstruction(channels), ChannelReconstruction(channels))
