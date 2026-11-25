import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .generated import GLayer


NUM_CLASSES = 11


class _ConvBlock(nn.Module):
    def __init__(self, ci, co, generated):
        super().__init__()
        self.g = GLayer(ci, co, *generated) if generated else None
        self.w = None if generated else nn.Parameter(
            torch.randn(co, ci, 3, 3) * (2.0 / (ci * 9)) ** 0.5
        )
        self.bn = nn.BatchNorm2d(co)

    def forward(self, x):
        weight = self.g() if self.g is not None else self.w
        return Fn.relu(self.bn(Fn.conv2d(x, weight, padding=1)))


class UNet(nn.Module):
    def __init__(self, channels, generated=None):
        super().__init__()
        self.e1 = _ConvBlock(1, channels, generated)
        self.e2 = _ConvBlock(channels, channels, generated)
        self.e3 = _ConvBlock(channels, channels, generated)
        self.b = _ConvBlock(channels, channels, generated)
        self.d3 = _ConvBlock(channels, channels, generated)
        self.d2 = _ConvBlock(channels, channels, generated)
        self.d1 = _ConvBlock(channels, channels, generated)
        self.head = nn.Conv2d(channels, NUM_CLASSES, 1)

    def body_params(self):
        return sum(
            parameter.numel()
            for name, parameter in self.named_parameters()
            if not name.startswith("head")
        )

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(Fn.max_pool2d(e1, 2))
        e3 = self.e3(Fn.max_pool2d(e2, 2))
        b = self.b(Fn.max_pool2d(e3, 2))
        d3 = self.d3(Fn.interpolate(b, size=e3.shape[-2:]) + e3)
        d2 = self.d2(Fn.interpolate(d3, size=e2.shape[-2:]) + e2)
        d1 = self.d1(Fn.interpolate(d2, size=e1.shape[-2:]) + e1)
        return self.head(d1)
