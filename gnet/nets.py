import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .params import make_param, GBank, PlainW, GW, GSharedW


class GConv(nn.Module):
    def __init__(self, ci, co, stride, spec, li, bank=None, k=3):
        super().__init__()
        self.p = make_param(spec, co, ci, k, li, bank)
        self.shape = (co, ci, k, k)
        self.stride = stride
        self.pad = k // 2
        self.ckpt = "" if isinstance(self.p, PlainW) else spec.get("ckpt", "")
        self.chunk = spec.get("chunk", 0) if isinstance(self.p, (GW, GSharedW)) else 0

    def weight(self):
        return self.p()

    def part(self, o0, o1, dtype):
        return self.p(o0, o1).to(dtype)

    def gen(self, dtype):
        with torch.autocast(device_type="cuda", enabled=False), torch.autocast(device_type="cpu", enabled=False):
            co = self.shape[0]
            if not self.chunk or self.chunk >= co:
                return self.p().to(dtype)
            cuts = list(range(0, co, self.chunk)) + [co]
            if torch.is_grad_enabled():
                parts = [checkpoint(self.part, a, b, dtype, use_reentrant=False) for a, b in zip(cuts[:-1], cuts[1:])]
            else:
                parts = [self.part(a, b, dtype) for a, b in zip(cuts[:-1], cuts[1:])]
            return torch.cat(parts, 0)

    def conv(self, x):
        return F.conv2d(x, self.gen(x.dtype), stride=self.stride, padding=self.pad)

    def forward(self, x):
        if self.ckpt and torch.is_grad_enabled():
            if self.ckpt == "all":
                return checkpoint(self.conv, x, use_reentrant=False)
            w = self.gen(x.dtype) if self.chunk else checkpoint(self.gen, x.dtype, use_reentrant=False)
            return F.conv2d(x, w, stride=self.stride, padding=self.pad)
        return self.conv(x)


def make_bank(spec, cmax, nlayers):
    if spec["kind"] != "gshared":
        return None
    return GBank(spec["gh"], spec["gh2"], cmax, nlayers, spec.get("enc", "sin"), spec.get("act", "sin"), spec.get("w0", 10.0), fast=spec.get("fast", True))


class Block(nn.Module):
    def __init__(self, ci, co, stride, spec, li, bank):
        super().__init__()
        self.c1 = GConv(ci, co, stride, spec, li, bank)
        self.b1 = nn.BatchNorm2d(co)
        self.c2 = GConv(co, co, 1, spec, li + 1, bank)
        self.b2 = nn.BatchNorm2d(co)
        self.sc = None
        if stride != 1 or ci != co:
            self.sc = nn.Sequential(nn.Conv2d(ci, co, 1, stride, bias=False), nn.BatchNorm2d(co))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + (x if self.sc is None else self.sc(x)))


class ResNetCifar(nn.Module):
    def __init__(self, spec, depth=20, width=16, ncls=10, in_ch=3):
        super().__init__()
        n = (depth - 2) // 6
        widths = [width, 2 * width, 4 * width]
        spec = dict(spec)
        spec["cmax"] = max(widths + [in_ch])
        self.bank = make_bank(spec, spec["cmax"], 1 + 6 * n)
        self.stem = GConv(in_ch, widths[0], 1, spec, 0, self.bank)
        self.bn0 = nn.BatchNorm2d(widths[0])
        blocks, ci, li = [], widths[0], 1
        for si, co in enumerate(widths):
            for bi in range(n):
                blocks.append(Block(ci, co, 2 if (bi == 0 and si > 0) else 1, spec, li, self.bank))
                ci, li = co, li + 2
        self.blocks = nn.Sequential(*blocks)
        self.dim = widths[-1]
        self.head = nn.Linear(self.dim, ncls)

    def features(self, x):
        x = F.relu(self.bn0(self.stem(x)))
        return self.blocks(x).mean((2, 3))

    def forward(self, x):
        return self.head(self.features(x))


class ResNet18Cifar(nn.Module):
    def __init__(self, spec, width=64, ncls=10, in_ch=3):
        super().__init__()
        widths = [width, 2 * width, 4 * width, 8 * width]
        spec = dict(spec)
        spec["cmax"] = max(widths + [in_ch])
        self.bank = make_bank(spec, spec["cmax"], 17)
        self.stem = GConv(in_ch, widths[0], 1, spec, 0, self.bank)
        self.bn0 = nn.BatchNorm2d(widths[0])
        blocks, ci, li = [], widths[0], 1
        for si, co in enumerate(widths):
            for bi in range(2):
                blocks.append(Block(ci, co, 2 if (bi == 0 and si > 0) else 1, spec, li, self.bank))
                ci, li = co, li + 2
        self.blocks = nn.Sequential(*blocks)
        self.dim = widths[-1]
        self.head = nn.Linear(self.dim, ncls)

    def features(self, x):
        x = F.relu(self.bn0(self.stem(x)))
        return self.blocks(x).mean((2, 3))

    def forward(self, x):
        return self.head(self.features(x))


class Conv4(nn.Module):
    def __init__(self, spec, width=64, ncls=10, in_ch=1):
        super().__init__()
        spec = dict(spec)
        spec["cmax"] = max(width, in_ch)
        self.bank = make_bank(spec, spec["cmax"], 4)
        self.convs = nn.ModuleList([GConv(in_ch if i == 0 else width, width, 1, spec, i, self.bank) for i in range(4)])
        self.bns = nn.ModuleList([nn.BatchNorm2d(width) for _ in range(4)])
        self.dim = width
        self.head = nn.Linear(width, ncls)

    def features(self, x):
        for c, b in zip(self.convs, self.bns):
            x = F.max_pool2d(F.relu(b(c(x))), 2)
        return x.mean((2, 3))

    def forward(self, x):
        return self.head(self.features(x))


def build(arch, spec, ncls, in_ch):
    if arch == "resnet18":
        return ResNet18Cifar(spec, spec.get("width", 64), ncls, in_ch)
    width = spec.get("width", 16 if arch.startswith("resnet") else 64)
    if arch.startswith("resnet"):
        return ResNetCifar(spec, int(arch[6:]), width, ncls, in_ch)
    if arch == "conv4":
        return Conv4(spec, width, ncls, in_ch)
    raise ValueError(arch)


def gconvs(net):
    return [m for m in net.modules() if isinstance(m, GConv)]
