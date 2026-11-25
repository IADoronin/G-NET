import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .layers import conv_block


def sincos(v, period, nfreq):
    v = v.float()
    cols = []
    for k in range(nfreq):
        w = 2 * math.pi * (2 ** k) / period
        cols += [torch.sin(w * v), torch.cos(w * v)]
    return torch.stack(cols, -1)


def rff(v, period, nf, seed):
    generator = torch.Generator().manual_seed(seed)
    frequencies = torch.randint(1, period // 2, (nf,), generator=generator).float()
    phases = torch.rand(nf, generator=generator) * 2 * math.pi
    angles = 2 * math.pi * v.float().unsqueeze(1) * frequencies / period + phases
    return torch.cat([torch.sin(angles), torch.cos(angles)], 1)


class GLayer(nn.Module):
    def __init__(self, ci, co, gh, gh2, kind="", li=0):
        super().__init__()
        self.ci, self.co, self.kind = ci, co, kind
        if kind == "rff":
            eo = rff(torch.arange(co), 64, 16, 100 + li)
            ei = rff(torch.arange(ci), 64, 16, 200 + li) if ci > 1 else torch.zeros(1, 32)
        else:
            eo = sincos(torch.arange(co), 64, 6)
            ei = sincos(torch.arange(ci), 64, 6) if ci > 1 else torch.zeros(1, 12)
        self.register_buffer("enc_o", eo)
        self.register_buffer("enc_i", ei)
        ky, kx = torch.meshgrid(torch.arange(3), torch.arange(3), indexing="ij")
        self.register_buffer(
            "enc_k",
            torch.cat([sincos(ky.flatten(), 4, 2), sincos(kx.flatten(), 4, 2)], 1),
        )
        self.Uo = nn.Linear(eo.shape[1], gh)
        self.Ui = nn.Linear(ei.shape[1], gh, bias=False)
        self.Uk = nn.Linear(8, gh, bias=False)
        self.V = nn.Linear(gh, gh2)
        self.u = nn.Linear(gh2, 1)
        self.gain = math.sqrt(2.0 / (ci * 9))
        self.w0 = float(os.environ.get("W0", "10"))

    def forward(self):
        a = (
            self.Uo(self.enc_o)[:, None, None, :]
            + self.Ui(self.enc_i)[None, :, None, :]
            + self.Uk(self.enc_k)[None, None, :, :]
        )
        h = torch.sin(self.w0 * a) if self.kind == "siren" else Fn.relu(a)
        weights = self.u(Fn.relu(self.V(h))).squeeze(-1)
        return (weights * self.gain).view(self.co, self.ci, 3, 3)


class GBody(nn.Module):
    def __init__(self, c, gh, gh2, kind=""):
        super().__init__()
        self.c = c
        self.gl = nn.ModuleList(
            [GLayer(1, c, gh, gh2, kind, 0)]
            + [GLayer(c, c, gh, gh2, kind, li) for li in range(1, 4)]
        )
        self.bn = nn.ModuleList([nn.BatchNorm2d(c) for _ in range(4)])

    def forward(self, z):
        for generator, bn in zip(self.gl, self.bn):
            z = Fn.max_pool2d(
                Fn.relu(bn(Fn.conv2d(z, generator(), padding=1))), 2
            )
        return z.flatten(1)

    def gparams(self):
        return list(self.gl.parameters())

    @torch.no_grad()
    def to_plain(self):
        c = self.c
        body = nn.Sequential(
            conv_block(1, c),
            *[conv_block(c, c) for _ in range(3)],
            nn.Flatten(),
        )
        for i, (generator, bn) in enumerate(zip(self.gl, self.bn)):
            body[i][0].weight.copy_(generator())
            body[i][0].bias.zero_()
            body[i][1].load_state_dict(bn.state_dict())
        return body


class GDeltaBody(nn.Module):
    def __init__(self, plain, gh, gh2, kind="siren"):
        super().__init__()
        self.plain = plain
        blocks = [module for module in plain if isinstance(module, nn.Sequential)]
        self.blocks = blocks
        self.gl = nn.ModuleList()
        for li, block in enumerate(blocks):
            co, ci = block[0].weight.shape[:2]
            generator = GLayer(ci, co, gh, gh2, kind, li)
            nn.init.zeros_(generator.u.weight)
            nn.init.zeros_(generator.u.bias)
            self.gl.append(generator)
        for parameter in plain.parameters():
            parameter.requires_grad_(False)

    def forward(self, z):
        for block, generator in zip(self.blocks, self.gl):
            z = Fn.max_pool2d(
                Fn.relu(
                    block[1](
                        Fn.conv2d(
                            z,
                            block[0].weight + generator(),
                            block[0].bias,
                            padding=1,
                        )
                    )
                ),
                2,
            )
        return z.flatten(1)

    def gparams(self):
        return list(self.gl.parameters())


class GShared(nn.Module):
    def __init__(self, gh, gh2, nlayers=16):
        super().__init__()
        self.register_buffer("enc_c", sincos(torch.arange(64), 64, 6))
        self.register_buffer("enc_l", sincos(torch.arange(nlayers), 16, 4))
        ky, kx = torch.meshgrid(torch.arange(3), torch.arange(3), indexing="ij")
        self.register_buffer(
            "enc_k",
            torch.cat([sincos(ky.flatten(), 4, 2), sincos(kx.flatten(), 4, 2)], 1),
        )
        self.Uo = nn.Linear(12, gh)
        self.Ui = nn.Linear(12, gh, bias=False)
        self.Uk = nn.Linear(8, gh, bias=False)
        self.Ul = nn.Linear(8, gh, bias=False)
        self.V = nn.Linear(gh, gh2)
        self.u = nn.Linear(gh2, 1)
        self.w0 = float(os.environ.get("W0", "10"))

    def forward(self, ci, co, li):
        eo = self.enc_c[:co]
        ei = self.enc_c[:ci] if ci > 1 else torch.zeros(1, 12)
        a = (
            self.Uo(eo)[:, None, None, :]
            + self.Ui(ei)[None, :, None, :]
            + self.Uk(self.enc_k)[None, None, :, :]
            + self.Ul(self.enc_l[li])
        )
        weights = self.u(Fn.relu(self.V(torch.sin(self.w0 * a)))).squeeze(-1)
        return (weights * math.sqrt(2.0 / (ci * 9))).view(co, ci, 3, 3)
