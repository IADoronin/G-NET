import torch
import torch.nn as nn
import torch.nn.functional as Fn
from wsreg.models.weight_mlp import D_IN, H1, H2, N_PARAMS, unflatten


def canonicalize(p):
    w = unflatten(p)
    W1, b1, W2, b2, W3, b3 = w["W1"], w["b1"], w["W2"], w["b2"], w["W3"], w["b3"]
    n1 = torch.sqrt((W1 ** 2).sum(-1) + b1 ** 2 + 1e-12)
    W1 = W1 / n1.unsqueeze(-1)
    b1 = b1 / n1
    W2 = W2 * n1.unsqueeze(-2)
    n2 = torch.sqrt((W2 ** 2).sum(-1) + b2 ** 2 + 1e-12)
    W2 = W2 / n2.unsqueeze(-1)
    b2 = b2 / n2
    W3 = W3 * n2.unsqueeze(-2)
    return W1, b1, W2, b2, W3, b3


def moments(v, dim):
    m = v.mean(dim)
    s = v.std(dim)
    mx = v.amax(dim)
    mn = v.amin(dim)
    l2 = torch.sqrt((v ** 2).sum(dim))
    return torch.stack([m, s, mx, mn, l2], -1)


class InvariantF(nn.Module):
    def __init__(self, k=32, h=16, emb=32, seed=0):
        super().__init__()
        self.h = h
        self.emb = emb
        gen = torch.Generator().manual_seed(seed)
        R = torch.randn(D_IN, k, generator=gen) / k ** 0.5
        self.register_buffer("R", R)
        d1 = k + 1 + 5 + 1
        d2 = k + 1 + 5 + 1
        self.phi1 = nn.Sequential(nn.Linear(d1, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.phi2 = nn.Sequential(nn.Linear(d2, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(2 * h + 2, emb), nn.ReLU(), nn.Linear(emb, emb))

    def features(self, p):
        W1, b1, W2, b2, W3, b3 = canonicalize(p)
        proj1 = W1 @ self.R
        out1 = W2.transpose(-1, -2)
        eff_out1 = (W3 @ W2).squeeze(-2)
        f1 = torch.cat([proj1, b1.unsqueeze(-1), moments(out1, -1), eff_out1.unsqueeze(-1)], -1)
        eff_in2 = W2 @ proj1
        f2 = torch.cat([eff_in2, b2.unsqueeze(-1), moments(W2, -1), W3.squeeze(-2).unsqueeze(-1)], -1)
        g = torch.cat([b3, torch.sqrt((W3 ** 2).sum(-1)).squeeze(-1).unsqueeze(-1)], -1)
        return f1, f2, g

    def neuron_features(self, p):
        f1, f2, g = self.features(p)
        return self.phi1(f1), self.phi2(f2), g

    def forward(self, p):
        a1, a2, g = self.neuron_features(p)
        z = self.rho(torch.cat([a1.mean(-2), a2.mean(-2), g], -1))
        return Fn.normalize(z, dim=-1)


class PlainF(nn.Module):
    def __init__(self, emb=32, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_PARAMS, h), nn.ReLU(), nn.Linear(h, emb))

    def forward(self, p):
        return Fn.normalize(self.net(p), dim=-1)


def supcon_loss(z, labels, temperature=0.1):
    sim = z @ z.t() / temperature
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    logprob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
    npos = pos.sum(1).clamp(min=1)
    return -(logprob * pos).sum(1).div(npos).mean()


def permute_and_scale(p, gen, scale=True):
    w = unflatten(p)
    W1, b1, W2, b2, W3, b3 = [w[k].clone() for k in ["W1", "b1", "W2", "b2", "W3", "b3"]]
    perm1 = torch.randperm(H1, generator=gen)
    perm2 = torch.randperm(H2, generator=gen)
    W1 = W1[..., perm1, :]
    b1 = b1[..., perm1]
    W2 = W2[..., :, perm1]
    W2 = W2[..., perm2, :]
    b2 = b2[..., perm2]
    W3 = W3[..., :, perm2]
    if scale:
        a1 = torch.exp(torch.randn(W1.shape[:-1], generator=gen) * 0.5)
        W1 = W1 * a1.unsqueeze(-1)
        b1 = b1 * a1
        W2 = W2 / a1.unsqueeze(-2)
        a2 = torch.exp(torch.randn(W2.shape[:-1], generator=gen) * 0.5)
        W2 = W2 * a2.unsqueeze(-1)
        b2 = b2 * a2
        W3 = W3 / a2.unsqueeze(-2)
    return torch.cat([W1.flatten(-2), b1, W2.flatten(-2), b2, W3.flatten(-2), b3], -1)


def count_params(m):
    return sum(x.numel() for x in m.parameters())
