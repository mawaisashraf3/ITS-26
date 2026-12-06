"""Global and efficient multi-scale attention for NCHW feature maps."""
import torch
from torch import nn


class GAM(nn.Module):
    """Global channel MLP followed by grouped spatial attention."""
    def __init__(self, channels, reduction=4, groups=4):
        super().__init__()
        hidden = max(groups, channels // reduction)
        groups = next(g for g in range(groups, 0, -1) if channels % g == hidden % g == 0)
        self.channel = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels))
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, hidden, 7, padding=3, groups=groups, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, channels, 7, padding=3, groups=groups, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.groups = groups

    def forward(self, feature):
        batch, channels, height, width = feature.shape
        gate = self.channel(feature.permute(0, 2, 3, 1)).sigmoid().permute(0, 3, 1, 2)
        weighted = feature * gate
        spatial = self.spatial(weighted).sigmoid()
        spatial = spatial.reshape(batch, self.groups, channels // self.groups, height, width)
        return weighted * spatial.transpose(1, 2).reshape_as(weighted)


class EMAAttention(nn.Module):
    """Grouped coordinate and 3×3 paths with cross-spatial mutual weighting."""
    def __init__(self, channels, groups=8):
        super().__init__()
        self.groups = next(g for g in range(groups, 0, -1) if channels % g == 0)
        width = channels // self.groups
        self.coordinate = nn.Conv2d(width, width, 1)
        self.local = nn.Conv2d(width, width, 3, padding=1)
        self.norm = nn.GroupNorm(width, width)

    def forward(self, feature):
        batch, channels, height, width = feature.shape
        group = feature.reshape(batch * self.groups, channels // self.groups, height, width)
        row = group.mean(dim=3, keepdim=True)
        col = group.mean(dim=2, keepdim=True).transpose(2, 3)
        coord = self.coordinate(torch.cat((row, col), 2))
        row, col = coord.split((height, width), dim=2)
        first = self.norm(group * row.sigmoid() * col.transpose(2, 3).sigmoid())
        second = self.local(group)
        q1 = first.mean((2, 3)).float().softmax(dim=1).unsqueeze(1)
        q2 = second.mean((2, 3)).float().softmax(dim=1).unsqueeze(1)
        gate = (q1 @ second.flatten(2).float() + q2 @ first.flatten(2).float()).sigmoid()
        return (group * gate.reshape(-1, 1, height, width).to(group.dtype)).reshape_as(feature)
