import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .generated import GLayer, GShared


class KConv(nn.Module):
    def __init__(self, ci, co, generated, layer_index):
        super().__init__()
        self.g = (
            GLayer(ci, co, generated[0], generated[1], generated[2], layer_index)
            if generated
            else None
        )
        self.w = (
            None
            if generated
            else nn.Parameter(torch.randn(co, ci, 3, 3) * (2.0 / (ci * 9)) ** 0.5)
        )

    def weight(self):
        return self.g() if self.g is not None else self.w


class ResBlock(nn.Module):
    def __init__(self, ci, co, stride, generated, layer_index):
        super().__init__()
        self.c1 = KConv(ci, co, generated, layer_index)
        self.c2 = KConv(co, co, generated, layer_index + 1)
        self.b1, self.b2 = nn.BatchNorm2d(co), nn.BatchNorm2d(co)
        self.stride = stride
        self.sc = (
            None
            if ci == co and stride == 1
            else nn.Sequential(
                nn.Conv2d(ci, co, 1, stride, bias=False),
                nn.BatchNorm2d(co),
            )
        )

    def forward(self, z):
        h = Fn.relu(
            self.b1(
                Fn.conv2d(z, self.c1.weight(), stride=self.stride, padding=1)
            )
        )
        h = self.b2(Fn.conv2d(h, self.c2.weight(), padding=1))
        return Fn.relu(h + (z if self.sc is None else self.sc(z)))


class ResBody(nn.Module):
    def __init__(self, c, generated=None, nb=2):
        super().__init__()
        self.stem = KConv(1, c, generated, 0)
        self.bn0 = nn.BatchNorm2d(c)
        blocks, ci, layer_index = [], c, 1
        for stage, co in enumerate([c, 2 * c, 4 * c]):
            for block_index in range(nb):
                stride = 2 if block_index == 0 and stage > 0 else 1
                blocks.append(ResBlock(ci, co, stride, generated, layer_index))
                ci, layer_index = co, layer_index + 2
        self.blocks = nn.Sequential(*blocks)
        self.dim = 4 * c

    def forward(self, z):
        z = Fn.relu(self.bn0(Fn.conv2d(z, self.stem.weight(), padding=1)))
        return self.blocks(z).mean((2, 3))

    def gparams(self):
        return [
            parameter
            for name, parameter in self.named_parameters()
            if ".g." in name or name.startswith("stem.g")
        ]


class SKConv(nn.Module):
    def __init__(self, ci, co, shared, layer_index):
        super().__init__()
        self.ci, self.co, self.li = ci, co, layer_index
        self.shared = [shared]

    def weight(self):
        return self.shared[0](self.ci, self.co, self.li)
