"""IR-SE face network (ArcFace / CurricularFace), used as encoder trunk and as identity metric.

Layer names follow https://github.com/TreB1eN/InsightFace_Pytorch, so its checkpoints load directly.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .assets import load

UNITS = {50: (3, 4, 14, 3), 101: (3, 13, 30, 3)}   # residual units per stage


class SE(nn.Module):
    def __init__(self, dim, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, dim // reduction, 1, bias=False)
        self.fc2 = nn.Conv2d(dim // reduction, dim, 1, bias=False)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        return x * self.fc2(F.relu(self.fc1(s))).sigmoid()


class Unit(nn.Module):
    def __init__(self, dim_in, dim, stride, se):
        super().__init__()
        self.shortcut_layer = nn.MaxPool2d(1, stride) if dim_in == dim else nn.Sequential(
            nn.Conv2d(dim_in, dim, 1, stride, bias=False), nn.BatchNorm2d(dim))
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(dim_in),
            nn.Conv2d(dim_in, dim, 3, 1, 1, bias=False), nn.PReLU(dim),
            nn.Conv2d(dim, dim, 3, stride, 1, bias=False), nn.BatchNorm2d(dim),
            *([SE(dim)] if se else []))

    def forward(self, x):
        return self.shortcut_layer(x) + self.res_layer(x)


class Trunk(nn.Module):
    """Returns the feature maps of the last three stages (strides 4, 8 and 16)."""

    def __init__(self, layers=50, se=True, in_channels=3):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64))
        dims, units = (64, 64, 128, 256, 512), []
        self.stage_ends = []
        for i, n in enumerate(UNITS[layers]):
            units += [Unit(dims[i] if j == 0 else dims[i + 1], dims[i + 1], 2 if j == 0 else 1, se) for j in range(n)]
            self.stage_ends.append(len(units) - 1)
        self.body = nn.Sequential(*units)

    def forward(self, x):
        x, maps = self.input_layer(x), []
        for i, unit in enumerate(self.body):
            x = unit(x)
            if i in self.stage_ends:
                maps.append(x)
        return maps[1:]

    def start_from_arcface(self):
        """Load the ArcFace weights. Input channels beyond red, green and blue start at zero."""
        state = {k: v for k, v in load('ir_se50').items() if 'output' not in k}
        first = torch.zeros_like(self.input_layer[0].weight, device='cpu')
        first[:, :3] = state['input_layer.0.weight']
        self.load_state_dict({**state, 'input_layer.0.weight': first})


class FaceID(Trunk):
    """112 px face crop in [-1, 1] -> unit-length identity embedding."""

    def __init__(self, layers=50, se=True, affine=True):
        super().__init__(layers, se)
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512), nn.Dropout(), nn.Flatten(), nn.Linear(512 * 7 * 7, 512),
            nn.BatchNorm1d(512, affine=affine))

    def forward(self, x):
        return F.normalize(self.output_layer(super().forward(x)[-1]), dim=1)
