import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encodings import channel_code, kernel_code, sincos, next_pow2


def he_std(ci, k):
    return math.sqrt(2.0 / (ci * k * k))


class PlainW(nn.Module):
    def __init__(self, co, ci, k):
        super().__init__()
        self.w = nn.Parameter(torch.randn(co, ci, k, k) * he_std(ci, k))

    def forward(self):
        return self.w


def act_fn(act, w0):
    if act == "sin":
        return lambda a: torch.sin(w0 * a)
    if act == "relu":
        return F.relu
    raise ValueError(act)


def sin_gen(A, B, V, u):
    co, gh = A.shape
    gh2 = V.weight.shape[0]
    Wv = V.weight[None]
    L = torch.cat([torch.sin(A)[:, None, :] * Wv, torch.cos(A)[:, None, :] * Wv, V.bias[None, :, None].expand(co, gh2, 1)], -1)
    R = torch.cat([torch.cos(B), torch.sin(B), torch.ones_like(B[:, :1])], -1).t()
    Z = torch.relu_(L.reshape(co * gh2, 2 * gh + 1) @ R).view(co, gh2, -1)
    return torch.matmul(u.weight, Z).squeeze(1) + u.bias


class GW(nn.Module):
    def __init__(self, co, ci, k, gh, gh2, enc="sin", act="sin", w0=10.0, period=64, seed=0, dl=4, fast=True):
        super().__init__()
        self.shape = (co, ci, k, k)
        self.gain = he_std(ci, k)
        self.act = act_fn(act, w0)
        self.fast = fast and act == "sin"
        self.w0 = w0
        if enc == "learned":
            self.eo = nn.Parameter(torch.randn(co, dl))
            self.ei = nn.Parameter(torch.randn(ci, dl))
        else:
            self.register_buffer("eo", channel_code(co, enc, period, seed))
            self.register_buffer("ei", channel_code(ci, enc, period, seed + 1))
        self.register_buffer("ek", kernel_code(k))
        self.Uo = nn.Linear(self.eo.shape[1], gh)
        self.Ui = nn.Linear(self.ei.shape[1], gh, bias=False)
        self.Uk = nn.Linear(8, gh, bias=False)
        self.V = nn.Linear(gh, gh2)
        self.u = nn.Linear(gh2, 1)

    def forward(self, o0=0, o1=None):
        eo = self.eo[o0:o1]
        shape = (eo.shape[0],) + self.shape[1:]
        if self.fast:
            A = self.w0 * self.Uo(eo)
            B = self.w0 * (self.Ui(self.ei)[:, None, :] + self.Uk(self.ek)[None, :, :]).reshape(-1, A.shape[1])
            return (sin_gen(A, B, self.V, self.u) * self.gain).view(shape)
        a = self.Uo(eo)[:, None, None, :] + self.Ui(self.ei)[None, :, None, :] + self.Uk(self.ek)[None, None, :, :]
        w = self.u(F.relu(self.V(self.act(a)))).squeeze(-1)
        return (w * self.gain).view(shape)


class GBank(nn.Module):
    def __init__(self, gh, gh2, cmax, nlayers, enc="sin", act="sin", w0=10.0, dl=12, fast=True):
        super().__init__()
        self.fast = fast and act == "sin"
        self.w0 = w0
        period = next_pow2(cmax)
        if enc == "learned":
            self.ec = nn.Parameter(torch.randn(cmax, dl))
        else:
            self.register_buffer("ec", channel_code(cmax, enc, period, 0))
        lp = next_pow2(max(2, nlayers))
        self.register_buffer("el", sincos(torch.arange(nlayers), lp, max(1, int(round(math.log2(lp))))))
        self.register_buffer("ek3", kernel_code(3))
        self.register_buffer("ek1", kernel_code(1))
        d = self.ec.shape[1]
        self.Uo = nn.Linear(d, gh)
        self.Ui = nn.Linear(d, gh, bias=False)
        self.Uk = nn.Linear(8, gh, bias=False)
        self.Ul = nn.Linear(self.el.shape[1], gh, bias=False)
        self.V = nn.Linear(gh, gh2)
        self.u = nn.Linear(gh2, 1)
        self.act = act_fn(act, w0)

    def weight(self, co, ci, k, li, o0=0, o1=None):
        ek = self.ek3 if k == 3 else self.ek1
        eo = self.ec[:co][o0:o1]
        co = eo.shape[0]
        if self.fast:
            A = self.w0 * (self.Uo(eo) + self.Ul(self.el[li]))
            B = self.w0 * (self.Ui(self.ec[:ci])[:, None, :] + self.Uk(ek)[None, :, :]).reshape(-1, A.shape[1])
            return (sin_gen(A, B, self.V, self.u) * he_std(ci, k)).view(co, ci, k, k)
        a = (self.Uo(eo)[:, None, None, :] + self.Ui(self.ec[:ci])[None, :, None, :]
             + self.Uk(ek)[None, None, :, :] + self.Ul(self.el[li]))
        w = self.u(F.relu(self.V(self.act(a)))).squeeze(-1)
        return (w * he_std(ci, k)).view(co, ci, k, k)


class GSharedW(nn.Module):
    def __init__(self, bank, co, ci, k, li):
        super().__init__()
        self.bank = [bank]
        self.args = (co, ci, k, li)

    def forward(self, o0=0, o1=None):
        return self.bank[0].weight(*self.args, o0=o0, o1=o1)


class CPW(nn.Module):
    def __init__(self, co, ci, k, rank):
        super().__init__()
        s = (he_std(ci, k) ** 2 / rank) ** 0.25
        self.A = nn.Parameter(torch.randn(co, rank) * s)
        self.B = nn.Parameter(torch.randn(ci, rank) * s)
        self.C = nn.Parameter(torch.randn(k, rank) * s)
        self.D = nn.Parameter(torch.randn(k, rank) * s)

    def forward(self):
        return torch.einsum("or,ir,yr,xr->oiyx", self.A, self.B, self.C, self.D)


class TuckerW(nn.Module):
    def __init__(self, co, ci, k, ro, ri):
        super().__init__()
        self.core = nn.Parameter(torch.randn(ro, ri, k, k) * he_std(ri, k))
        self.Uo = nn.Parameter(torch.randn(co, ro) / math.sqrt(ro))
        self.Ui = nn.Parameter(torch.randn(ci, ri) * math.sqrt(ri / ci))

    def forward(self):
        return torch.einsum("abyx,oa,ib->oiyx", self.core, self.Uo, self.Ui)


class HashedW(nn.Module):
    def __init__(self, co, ci, k, nbuckets, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(1000 + seed)
        n = co * ci * k * k
        self.shape = (co, ci, k, k)
        self.w = nn.Parameter(torch.randn(nbuckets) * he_std(ci, k))
        self.register_buffer("idx", torch.randint(0, nbuckets, (n,), generator=gen))
        self.register_buffer("sign", torch.randint(0, 2, (n,), generator=gen).float() * 2 - 1)

    def forward(self):
        return (self.w[self.idx] * self.sign).view(self.shape)


def make_param(spec, co, ci, k, li, bank=None):
    kind = spec["kind"]
    if kind in ("plain", "narrow"):
        return PlainW(co, ci, k)
    if kind == "g":
        return GW(co, ci, k, spec["gh"], spec["gh2"], spec.get("enc", "sin"), spec.get("act", "sin"),
                  spec.get("w0", 10.0), next_pow2(spec.get("cmax", 64)), seed=2 * li, dl=spec.get("dl", 4), fast=spec.get("fast", True))
    if kind == "gshared":
        return GSharedW(bank, co, ci, k, li)
    if kind == "cp":
        r = max(1, int(round(co * ci * k * k / (spec["ratio"] * (co + ci + 2 * k)))))
        return CPW(co, ci, k, r)
    if kind == "tucker":
        return TuckerW(co, ci, k, max(1, int(round(spec["t"] * co))), max(1, int(round(spec["t"] * ci))))
    if kind == "hashed":
        return HashedW(co, ci, k, max(1, int(round(co * ci * k * k / spec["ratio"]))), seed=li)
    raise ValueError(kind)
