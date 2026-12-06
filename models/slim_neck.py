"""GSConv and a lightweight cross-stage neck block."""
import torch
from torch import nn
from ultralytics.nn.modules import Conv


class GSConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel=1, stride=1):
        super().__init__()
        if out_channels % 2:
            raise ValueError("GSConv requires an even output width.")
        hidden = out_channels // 2
        self.primary = Conv(in_channels, hidden, kernel, stride)
        self.cheap = Conv(hidden, hidden, 5, 1, g=hidden)

    def forward(self, x):
        base = self.primary(x)
        return torch.stack((base, self.cheap(base)), dim=2).flatten(1, 2)


class SlimNeck(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        hidden = out_channels // 2
        self.main = GSConv(in_channels, hidden)
        self.refine = GSConv(hidden, hidden, kernel=3)
        self.skip = Conv(in_channels, hidden, 1)
        self.merge = Conv(out_channels, out_channels, 1)

    def forward(self, x):
        main = self.main(x)
        return self.merge(torch.cat((main + self.refine(main), self.skip(x)), dim=1))
