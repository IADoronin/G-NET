import math
import torch


def next_pow2(n):
    p = 1
    while p < n:
        p = p * 2
    return p


def sincos(v, period, nfreq):
    v = v.float()
    cols = []
    for k in range(nfreq):
        w = 2 * math.pi * (2 ** k) / period
        cols.append(torch.sin(w * v))
        cols.append(torch.cos(w * v))
    return torch.stack(cols, -1)


def gray(v, nbits):
    g = v ^ (v // 2)
    bits = [((g // (2 ** b)) % 2).float() * 2 - 1 for b in range(nbits)]
    return torch.stack(bits, -1)


def rff(v, period, nf, seed):
    gen = torch.Generator().manual_seed(seed)
    f = torch.randint(1, max(2, period // 2), (nf,), generator=gen).float()
    ph = torch.rand(nf, generator=gen) * 2 * math.pi
    a = 2 * math.pi * v.float().unsqueeze(1) * f / period + ph
    return torch.cat([torch.sin(a), torch.cos(a)], 1)


def channel_code(n, kind, period, seed=0):
    idx = torch.arange(n)
    nb = max(1, int(round(math.log2(period))))
    if kind == "sin":
        return sincos(idx, period, nb)
    if kind == "gray":
        return gray(idx, nb)
    if kind == "rff":
        return rff(idx, period, 16, seed)
    raise ValueError(kind)


def kernel_code(k):
    if k == 1:
        return torch.zeros(1, 8)
    ky, kx = torch.meshgrid(torch.arange(k), torch.arange(k), indexing="ij")
    return torch.cat([sincos(ky.flatten(), 4, 2), sincos(kx.flatten(), 4, 2)], 1)
