"""Independent star, multidimensional fusion and Haar feature experiments."""
import torch
from torch import nn
from torch.nn import functional as F


class StarFeature(nn.Module):
    """Residual multiplicative feature expansion inspired by the star operation."""
    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.a = nn.Conv2d(channels, 2 * channels, 1)
        self.b = nn.Conv2d(channels, 2 * channels, 1)
        self.project = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, x):
        feature = self.spatial(x)
        return x + self.project(F.relu6(self.a(feature)) * self.b(feature))


class MAFFusion(nn.Module):
    """Aligned-input gating with separate spatial and global descriptors."""
    def __init__(self, branches):
        super().__init__()
        self.spatial = nn.Conv2d(branches, branches, 3, padding=1)
        self.global_gate = nn.Conv2d(branches, branches, 1)
        for layer in (self.spatial, self.global_gate):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        descriptor = torch.cat([x.mean(1, keepdim=True) for x in inputs], dim=1)
        weights = (self.spatial(descriptor) + self.global_gate(descriptor.mean((2, 3), keepdim=True)))
        weights = len(inputs) * weights.float().softmax(1).to(inputs[0].dtype)
        return torch.cat([x * weights[:, i:i+1] for i, x in enumerate(inputs)], dim=1)


class HaarFeature(nn.Module):
    """Fixed orthonormal Haar analysis/synthesis with learned subband gains."""
    def __init__(self, channels):
        super().__init__()
        filters = torch.tensor([[[1, 1], [1, 1]], [[1, -1], [1, -1]],
                                [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]]) / 2
        self.register_buffer("filters", filters[:, None].repeat(channels, 1, 1, 1))
        self.gains = nn.Parameter(torch.ones(1, 4 * channels, 1, 1))
        self.channels = channels

    def forward(self, x):
        height, width = x.shape[-2:]
        padded = F.pad(x, (0, width % 2, 0, height % 2), mode="replicate")
        filters = self.filters.to(x.dtype)
        wave = F.conv2d(padded, filters, stride=2, groups=self.channels)
        restored = F.conv_transpose2d(wave * self.gains.to(wave.dtype), filters,
                                      stride=2, groups=self.channels)
        return restored[:, :, :height, :width]
