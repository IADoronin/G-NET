import math
import torch
import torch.nn as nn
from .weight_mlp import D_IN, H1, H2


def gray_bits(v, nbits):
    g = v ^ (v >> 1)
    return torch.stack([((g >> k) & 1) for k in range(nbits)], -1).float()


def bin_bits(v, nbits):
    return torch.stack([((v >> k) & 1) for k in range(nbits)], -1).float()


def sincos(v, period, nfreq):
    v = v.float()
    cols = []
    for k in range(nfreq):
        w = 2 * math.pi * (2 ** k) / period
        cols += [torch.sin(w * v), torch.cos(w * v)]
    return torch.stack(cols, -1)


def encodings(enc):
    pix = torch.arange(D_IN)
    px, py = pix % 28, pix // 28
    n1 = torch.arange(H1)
    n2 = torch.arange(H2)
    if enc == "sin":
        return torch.cat([sincos(px, 32, 5), sincos(py, 32, 5)], -1), sincos(n1, 64, 6), sincos(n2, 32, 5)
    return torch.cat([gray_bits(px, 5), gray_bits(py, 5)], -1), bin_bits(n1, 6), bin_bits(n2, 5)


def features(enc):
    e_pix, e_n1, e_n2 = encodings(enc)
    a, b = torch.meshgrid(torch.arange(H1), torch.arange(D_IN), indexing="ij")
    f1 = torch.cat([e_pix[b.reshape(-1)], e_n1[a.reshape(-1)]], -1)
    a, b = torch.meshgrid(torch.arange(H2), torch.arange(H1), indexing="ij")
    f2 = torch.cat([e_n1[b.reshape(-1)], e_n2[a.reshape(-1)]], -1)
    return f1, f2, e_n1, e_n2


class GNet(nn.Module):
    def __init__(self, d_in, h, h2=None):
        super().__init__()
        if h2 is None:
            self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, 1))
        else:
            self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)


def build_gnets(enc, gh, gh2):
    f1, f2, e1, e2 = features(enc)
    return [GNet(f1.shape[1], gh, gh2), GNet(f2.shape[1], gh, gh2), GNet(e1.shape[1], 5), GNet(e2.shape[1], 5)]


def load_body(path):
    z = torch.load(path)
    return torch.cat([z["W1"].reshape(-1), z["b1"], z["W2"].reshape(-1), z["b2"]])


def stack_params(gnets, n):
    out = []
    for g in gnets:
        for p in g.parameters():
            out.append(p.detach().unsqueeze(0).expand(n, *p.shape).clone())
    return out


def batched_decode(theta, f1, f2, e1, e2, n_pix, chunk_rows=None):
    i = 0
    res = []
    for k, (feat, rows) in enumerate([(f1, (H1, D_IN)), (f2, (H2, H1)), (e1, (H1,)), (e2, (H2,))]):
        n_lin = 3 if k < 2 else 2
        ps = theta[i:i + 2 * n_lin]
        i += 2 * n_lin
        h = feat.unsqueeze(0)
        for j in range(n_lin):
            Wt, bt = ps[2 * j], ps[2 * j + 1]
            h = torch.einsum("bnd,bhd->bnh", h.expand(Wt.shape[0], -1, -1) if h.shape[0] == 1 else h, Wt) + bt.unsqueeze(1)
            if j < n_lin - 1:
                h = torch.relu(h)
        res.append(h.squeeze(-1).reshape(Wt.shape[0], *rows))
    return res


def factor_decode(theta, e_pix, e_n1, e_n2):
    L1W, L1b, L2W, L2b, L3W, L3b = theta[0:6]
    dp = e_pix.shape[1]
    A = torch.einsum("pd,bhd->bph", e_pix, L1W[:, :, :dp])
    N = torch.einsum("nd,bhd->bnh", e_n1, L1W[:, :, dp:])
    h = torch.relu(N[:, :, None, :] + A[:, None, :, :] + L1b[:, None, None, :])
    h = torch.relu(torch.einsum("bnph,bkh->bnpk", h, L2W) + L2b[:, None, None, :])
    W1 = torch.einsum("bnpk,bk->bnp", h, L3W[:, 0]) + L3b[:, None, :]
    M1W, M1b, M2W, M2b, M3W, M3b = theta[6:12]
    d1 = e_n1.shape[1]
    Pre = torch.einsum("nd,bhd->bnh", e_n1, M1W[:, :, :d1])
    Post = torch.einsum("nd,bhd->bnh", e_n2, M1W[:, :, d1:])
    h = torch.relu(Post[:, :, None, :] + Pre[:, None, :, :] + M1b[:, None, None, :])
    h = torch.relu(torch.einsum("bnph,bkh->bnpk", h, M2W) + M2b[:, None, None, :])
    W2 = torch.einsum("bnpk,bk->bnp", h, M3W[:, 0]) + M3b[:, None, :]
    outs = []
    for k, e in [(12, e_n1), (16, e_n2)]:
        aW, ab, cW, cb = theta[k:k + 4]
        h = torch.relu(torch.einsum("nd,bhd->bnh", e, aW) + ab[:, None, :])
        outs.append(torch.einsum("bnh,bh->bn", h, cW[:, 0]) + cb)
    return W1, outs[0], W2, outs[1]
