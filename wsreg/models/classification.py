import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .generated import GBody, GShared
from .layers import conv_block
from .resnet import ResBody, SKConv
from .weight_mlp import D_IN


class CosHead(nn.Module):
    def __init__(self, dim, nc):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(nc, dim) * 0.1)
        self.scale = nn.Parameter(torch.tensor(10.0))

    def forward(self, features):
        return self.scale * Fn.normalize(features, dim=1) @ Fn.normalize(
            self.weight, dim=1
        ).t()


class Net(nn.Module):
    def __init__(self, arch, nc, size=28):
        super().__init__()
        self.size = size
        if arch.startswith("sgres"):
            self._init_shared_resnet(arch, nc)
        elif arch.startswith(("res", "gres")):
            self._init_resnet(arch, nc)
        else:
            self._init_standard(arch, nc, size)

    def _init_shared_resnet(self, arch, nc):
        parts = arch[5:].split("_")
        channels, gh, gh2 = int(parts[0]), int(parts[1]), int(parts[2])
        body = ResBody(channels, None)
        body.gs = GShared(gh, gh2)
        body.stem = SKConv(1, channels, body.gs, 0)
        layer_index = 1
        for block in body.blocks:
            block.c1 = SKConv(
                block.c1.w.shape[1],
                block.c1.w.shape[0],
                body.gs,
                layer_index,
            )
            block.c2 = SKConv(
                block.c2.w.shape[1],
                block.c2.w.shape[0],
                body.gs,
                layer_index + 1,
            )
            layer_index += 2
        self.body = body
        self.dim = body.dim
        self.head = nn.Linear(self.dim, nc)

    def _init_resnet(self, arch, nc):
        if arch.startswith("gres"):
            parts = arch[4:].split("_")
            channels, gh, gh2 = int(parts[0]), int(parts[1]), int(parts[2])
            self.body = ResBody(channels, (gh, gh2, "siren"))
        else:
            self.body = ResBody(int(arch[3:]))
        self.dim = self.body.dim
        self.head = nn.Linear(self.dim, nc)

    def _init_standard(self, arch, nc, size):
        cosine_head = arch.endswith("c")
        base_arch = arch.rstrip("c")
        if base_arch.startswith("g"):
            parts = base_arch[1:].split("_")
            channels, gh, gh2 = [int(value) for value in parts[:3]]
            kind = parts[3] if len(parts) > 3 else ""
            self.body = GBody(channels, gh, gh2, kind)
            self.dim = channels
            self.head = nn.Linear(channels, nc)
        elif base_arch.startswith("fc"):
            hidden_sizes = [int(value) for value in base_arch[2:].split("-")]
            layers, previous = [], D_IN
            for hidden_size in hidden_sizes:
                layers.extend([nn.Linear(previous, hidden_size), nn.ReLU()])
                previous = hidden_size
            self.body = nn.Sequential(nn.Flatten(), *layers)
            self.dim = previous
            self.head = self._make_head(cosine_head, self.dim, nc)
        else:
            channels = int(base_arch[4:])
            block_count = 4 if size <= 28 else 5
            self.body = nn.Sequential(
                conv_block(1, channels),
                *[conv_block(channels, channels) for _ in range(block_count - 1)],
                nn.Flatten(),
            )
            self.dim = channels
            self.head = self._make_head(cosine_head, self.dim, nc)

    @staticmethod
    def _make_head(cosine, dim, nc):
        return CosHead(dim, nc) if cosine else nn.Linear(dim, nc)

    def forward(self, z):
        return self.head(self.body(z.view(-1, 1, self.size, self.size)))
