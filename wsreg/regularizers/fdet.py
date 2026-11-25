import torch
import torch.nn as nn
from .fnet import InvariantF, canonicalize, moments


class DetF(InvariantF):
    def __init__(self, d, h=64, k=32, seed=0):
        super().__init__(k=k, h=h, emb=d, seed=seed)
        m = max(d, 64)
        self.d = d
        self.rho = nn.Sequential(nn.Linear(2 * h + 2, m), nn.ReLU(), nn.Linear(m, d))

    def forward(self, p):
        a1, a2, g = self.neuron_features(p)
        return self.rho(torch.cat([a1.mean(-2), a2.mean(-2), g], -1))


def gn_project(Fm, P, iters=6, eps=1e-5, max_rel=0.1):
    shape = P.shape
    P2 = P.detach().reshape(-1, shape[-1])
    Pv = P2.clone().requires_grad_(True)
    out = Fm(Pv)
    b = out.detach()
    v = torch.zeros_like(out, requires_grad=True)
    g = torch.autograd.grad(out, Pv, v, create_graph=True)[0]

    def JT(a):
        return torch.autograd.grad(out, Pv, a, retain_graph=True)[0]

    def Jv(u):
        return torch.autograd.grad(g, v, u, retain_graph=True)[0]

    a = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = (r * r).sum(1)
    for _ in range(iters):
        Ap = Jv(JT(p)) + eps * p
        alpha = rs / (p * Ap).sum(1).clamp_min(1e-20)
        a = a + alpha[:, None] * p
        r = r - alpha[:, None] * Ap
        rs_new = (r * r).sum(1)
        p = r + (rs_new / rs.clamp_min(1e-20))[:, None] * p
        rs = rs_new
    delta = JT(a).detach()
    n = delta.norm(dim=1).clamp_min(1e-12)
    cap = max_rel * P2.norm(dim=1)
    scale = (cap / n).clamp(max=1.0)
    step = delta * scale[:, None]
    with torch.no_grad():
        best_c = torch.zeros(P2.shape[0])
        best_f = b.norm(dim=1)
        for c in [1.0, 0.5, 0.25, 0.125]:
            fc = Fm(P2 - c * step).norm(dim=1)
            better = fc < best_f
            best_c = torch.where(better, torch.full_like(best_c, c), best_c)
            best_f = torch.where(better, fc, best_f)
    step = step * best_c[:, None]
    Pn = P2 - step
    return Pn.reshape(shape), b.norm(dim=1), best_f, step.norm(dim=1) / P2.norm(dim=1)


def jacobian_spectrum(Fm, P):
    Pv = P.detach().clone().requires_grad_(True)
    out = Fm(Pv)
    rows = []
    for k in range(out.shape[1]):
        rows.append(torch.autograd.grad(out[:, k].sum(), Pv, retain_graph=True)[0])
    J = torch.stack(rows, 1)
    res = []
    for i in range(J.shape[0]):
        s = torch.linalg.svdvals(J[i])
        pr = float((s ** 2).sum() ** 2 / (s ** 4).sum())
        nz = int((s > 0.01 * s.max()).sum())
        res.append((pr, nz, s))
    return res


class DetFS(DetF):
    def features(self, p):
        W1, b1, W2, b2, W3, b3 = canonicalize(p)
        n3 = torch.sqrt((W3 ** 2).sum((-1, -2)) + (b3 ** 2).sum(-1) + 1e-12)
        W3 = W3 / n3[..., None, None]
        b3 = b3 / n3[..., None]
        proj1 = W1 @ self.R
        out1 = W2.transpose(-1, -2)
        eff_out1 = (W3 @ W2).squeeze(-2)
        f1 = torch.cat([proj1, b1.unsqueeze(-1), moments(out1, -1), eff_out1.unsqueeze(-1)], -1)
        eff_in2 = W2 @ proj1
        f2 = torch.cat([eff_in2, b2.unsqueeze(-1), moments(W2, -1), W3.squeeze(-2).unsqueeze(-1)], -1)
        g = torch.cat([b3, b3.abs()], -1)
        return f1, f2, g


def load_detector(path):
    fz = torch.load(path)
    cls = DetFS if fz.get("cls") == "S" else DetF
    m = cls(fz["d"], h=fz.get("h", 64))
    m.load_state_dict(fz["state"])
    m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m
