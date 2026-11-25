import sys
import os
import gzip
import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ENC = sys.argv[1]
H = int(sys.argv[2])
out = sys.argv[3]
ITERS = int(sys.argv[4]) if len(sys.argv) > 4 else 500
MATCH = int(sys.argv[5]) if len(sys.argv) > 5 else 0
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 0
LAM = 20.0
IMG_PER_ITER = 10000
BATCH = 100
LR_P = 1e-3
LR_G = 1e-3
G_STEPS = 600
G_BATCH = 4096
N_W1_SAMPLE = 100000
DATA = "/home/claude/data/mnist"
torch.manual_seed(SEED)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))


def load_idx(name):
    with gzip.open(os.path.join(DATA, name), "rb") as f:
        b = f.read()
    magic = int.from_bytes(b[:4], "big")
    nd = magic & 0xFF
    dims = [int.from_bytes(b[4 + 4 * i:8 + 4 * i], "big") for i in range(nd)]
    return torch.frombuffer(bytearray(b[4 + 4 * nd:]), dtype=torch.uint8).view(*dims)


xtr = load_idx("train-images-idx3-ubyte.gz").reshape(-1, 784).float() / 255
ytr = load_idx("train-labels-idx1-ubyte.gz").long()
xte = load_idx("t10k-images-idx3-ubyte.gz").reshape(-1, 784).float() / 255
yte = load_idx("t10k-labels-idx1-ubyte.gz").long()
N_IN, N_HID, N_OUT = 784, 800, 10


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


pix = torch.arange(N_IN)
px, py = pix % 28, pix // 28
hid = torch.arange(N_HID)
if ENC == "gray":
    enc_in = torch.cat([gray_bits(px, 5), gray_bits(py, 5)], -1)
    enc_hid = bin_bits(hid + 1, 10)
elif ENC == "sin":
    enc_in = torch.cat([sincos(px, 32, 5), sincos(py, 32, 5)], -1)
    enc_hid = sincos(hid + 1, 1024, 10)
else:
    raise SystemExit("ENC must be gray or sin")
enc_out = torch.eye(N_OUT)
D_IN, D_HID, D_OUT = enc_in.shape[1], enc_hid.shape[1], enc_out.shape[1]

ii, jj = torch.meshgrid(hid, pix, indexing="ij")
feat_w1 = torch.cat([enc_in[jj.reshape(-1)], enc_hid[ii.reshape(-1)]], -1)
oo, hh = torch.meshgrid(torch.arange(N_OUT), hid, indexing="ij")
feat_w2 = torch.cat([enc_hid[hh.reshape(-1)], enc_out[oo.reshape(-1)]], -1)
feat_b1 = enc_hid


class Sin(nn.Module):
    def __init__(self, w0):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)


ACT = os.environ.get("ACT", "relu")


def act1():
    return Sin(float(os.environ.get("W0", "10"))) if ACT == "sin" else nn.ReLU()


class GNetHybrid(nn.Module):
    def __init__(self, d_in, h, h2, ns):
        super().__init__()
        self.ns = ns
        self.sp = nn.Linear(ns, h) if ns > 0 else None
        self.lb = nn.Linear(d_in - ns, h)
        self.w0 = float(os.environ.get("W0", "10"))
        self.rest = nn.Sequential(nn.ReLU(), nn.Linear(h, 1)) if h2 is None else nn.Sequential(nn.ReLU(), nn.Linear(h, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, x):
        z = torch.sin(self.w0 * self.lb(x[..., self.ns:]))
        if self.sp is not None:
            z = z + self.sp(x[..., :self.ns])
        return self.rest(z).squeeze(-1)


class GNet(nn.Module):
    def __init__(self, d_in, h, h2=None):
        super().__init__()
        if h2 is None:
            self.net = nn.Sequential(nn.Linear(d_in, h), act1(), nn.Linear(h, 1))
        else:
            self.net = nn.Sequential(nn.Linear(d_in, h), act1(), nn.Linear(h, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def build(h, h2, hb, d_in=None, d_hid=None):
    d_in = D_IN if d_in is None else d_in
    d_hid = D_HID if d_hid is None else d_hid
    if ACT == "hybrid":
        return GNetHybrid(d_in + d_hid, h, h2, d_in), GNetHybrid(d_hid + D_OUT, h, h2, 0), GNetHybrid(d_hid, hb, None, 0)
    return GNet(d_in + d_hid, h, h2), GNet(d_hid + D_OUT, h, h2), GNet(d_hid, hb)


def total_params(h, h2, hb, d_in=None, d_hid=None):
    g1, g2, gb = build(h, h2, hb, d_in, d_hid)
    return n_params(g1) + n_params(g2) + n_params(gb) + N_OUT


H2 = {5: 5, 20: 10, 30: 10}.get(H, max(H // 3, 2))
HB = 5
target = total_params(H, H2, HB, 10, 10)
if ENC == "sin" and MATCH:
    best = None
    for h in range(2, 80):
        h2 = max(round(h / 3), 2)
        p = total_params(h, h2, HB)
        if best is None or abs(p - target) < abs(best[2] - target):
            best = (h, h2, p)
    gray_params = target
    H, H2 = best[0], best[1]
g1, g2, gb = build(H, H2, HB)
if ENC == "sin" and MATCH:
    print("sin encoding matched to gray GN%d params %d: using h %d h2 %d" % (int(sys.argv[2]), gray_params, H, H2), flush=True)
g_params = n_params(g1) + n_params(g2) + n_params(gb) + N_OUT
P_PARAMS = N_IN * N_HID + N_HID + N_HID * N_OUT + N_OUT
print("enc %s | g-nets: W1 %d, W2 %d, b1 %d params (+%d uncompressed output biases) = %d | p-net %d | compression %.0fx" % (
    ENC, n_params(g1), n_params(g2), n_params(gb), N_OUT, g_params, P_PARAMS, P_PARAMS / g_params), flush=True)
opt_g = torch.optim.Adam(list(g1.parameters()) + list(g2.parameters()) + list(gb.parameters()), lr=LR_G)

W1 = (torch.randn(N_HID, N_IN) * (2.0 / N_IN) ** 0.5).requires_grad_(True)
b1 = torch.zeros(N_HID, requires_grad=True)
W2 = (torch.randn(N_OUT, N_HID) * (2.0 / N_HID) ** 0.5).requires_grad_(True)
b2 = torch.zeros(N_OUT, requires_grad=True)
opt_p = torch.optim.Adam([W1, b1, W2, b2], lr=LR_P)


def forward(x, w1, bb1, w2, bb2):
    return Fn.relu(x @ w1.t() + bb1) @ w2.t() + bb2


@torch.no_grad()
def accuracy(w1, bb1, w2, bb2):
    return float((forward(xte, w1, bb1, w2, bb2).argmax(1) == yte).float().mean())


def auroc_bin(scores, labels):
    r = scores.argsort().argsort().float() + 1
    npos = labels.sum()
    nneg = labels.shape[0] - npos
    return float((r[labels > 0.5].sum() - npos * (npos + 1) / 2) / (npos * nneg))


xtr_eval = xtr[torch.randperm(xtr.shape[0], generator=torch.Generator().manual_seed(99))[:10000]]
ytr_eval = ytr[torch.randperm(ytr.shape[0], generator=torch.Generator().manual_seed(99))[:10000]]


@torch.no_grad()
def metrics(w1, bb1, w2, bb2):
    lg_tr = forward(xtr_eval, w1, bb1, w2, bb2)
    lg_te = forward(xte, w1, bb1, w2, bb2)
    pr = torch.softmax(lg_te, 1)
    au = sum(auroc_bin(pr[:, c], (yte == c).float()) for c in range(N_OUT)) / N_OUT
    return {"train_loss": float(Fn.cross_entropy(lg_tr, ytr_eval)), "val_loss": float(Fn.cross_entropy(lg_te, yte)),
            "acc": float((lg_te.argmax(1) == yte).float().mean()), "auroc": au}


@torch.no_grad()
def decode():
    return g1(feat_w1).view(N_HID, N_IN), g2(feat_w2).view(N_OUT, N_HID), gb(feat_b1)


gen = torch.Generator().manual_seed(SEED + 1)
log = []
t0 = time.time()
ptr = 0
perm = torch.randperm(xtr.shape[0], generator=gen)
start = 0
ckpt = out.replace(".json", "_ckpt.pt")
if os.path.exists(ckpt):
    ck = torch.load(ckpt)
    with torch.no_grad():
        W1.copy_(ck["W1"]); b1.copy_(ck["b1"]); W2.copy_(ck["W2"]); b2.copy_(ck["b2"])
    g1.load_state_dict(ck["g1"]); g2.load_state_dict(ck["g2"]); gb.load_state_dict(ck["gb"])
    opt_p.load_state_dict(ck["opt_p"]); opt_g.load_state_dict(ck["opt_g"])
    gen.set_state(ck["gen"]); perm = ck["perm"]; ptr = ck["ptr"]; log = ck["log"]; start = ck["iter"] + 1
    print("resumed from iteration", start, flush=True)
for n in range(start, ITERS):
    for _ in range(IMG_PER_ITER // BATCH):
        if ptr + BATCH > xtr.shape[0]:
            perm = torch.randperm(xtr.shape[0], generator=gen)
            ptr = 0
        idx = perm[ptr:ptr + BATCH]
        ptr += BATCH
        loss = Fn.cross_entropy(forward(xtr[idx], W1, b1, W2, b2), ytr[idx])
        opt_p.zero_grad()
        loss.backward()
        opt_p.step()
    m_tr = metrics(W1, b1, W2, b2)
    acc_trained = m_tr["acc"]
    t1 = W1.detach().reshape(-1)
    t2 = W2.detach().reshape(-1)
    tb = b1.detach()
    sub = torch.randint(0, t1.shape[0], (N_W1_SAMPLE,), generator=gen)
    f1s, t1s = feat_w1[sub], t1[sub]
    for _ in range(G_STEPS):
        bi = torch.randint(0, N_W1_SAMPLE, (G_BATCH,), generator=gen)
        l1 = Fn.mse_loss(g1(f1s[bi]), t1s[bi])
        l2 = Fn.mse_loss(g2(feat_w2), t2)
        lb = Fn.mse_loss(gb(feat_b1), tb)
        opt_g.zero_grad()
        (l1 + l2 + lb).backward()
        opt_g.step()
    G1, G2, Gb = decode()
    mse1 = float(Fn.mse_loss(G1, W1.detach()))
    rel1 = float(((G1 - W1.detach()) ** 2).sum() / (W1.detach() ** 2).sum())
    eps = math.exp(-n / LAM)
    m_in = metrics(G1, Gb, G2, b2.detach())
    acc_innate = m_in["acc"]
    with torch.no_grad():
        W1.copy_(G1 + eps * (W1 - G1))
        b1.copy_(Gb + eps * (b1 - Gb))
        W2.copy_(G2 + eps * (W2 - G2))
    acc_reinit = accuracy(W1, b1, W2, b2)
    rec = {"iter": n, "acc_trained": acc_trained, "acc_innate": acc_innate, "acc_reinit": acc_reinit, "eps": eps, "mse_w1": mse1, "rel_err_w1": rel1,
           "trained": m_tr, "innate": m_in}
    log.append(rec)
    if n % 10 == 0 or n == ITERS - 1:
        print("iter %d | trained acc %.4f auroc %.4f | innate (pure g-net) acc %.4f auroc %.4f train loss %.3f val loss %.3f | after reinit (eps %.3f) %.4f | W1 rel err %.3f | t %.0fs" % (
            n, acc_trained, m_tr["auroc"], acc_innate, m_in["auroc"], m_in["train_loss"], m_in["val_loss"], eps, acc_reinit, rel1, time.time() - t0), flush=True)
        json.dump({"enc": ENC, "H": H, "H2": H2, "g_params": g_params, "p_params": P_PARAMS, "log": log}, open(out, "w"))
        torch.save({"W1": W1.detach(), "b1": b1.detach(), "W2": W2.detach(), "b2": b2.detach(), "g1": g1.state_dict(), "g2": g2.state_dict(), "gb": gb.state_dict(),
                    "opt_p": opt_p.state_dict(), "opt_g": opt_g.state_dict(), "gen": gen.get_state(), "perm": perm, "ptr": ptr, "log": log, "iter": n}, ckpt)
torch.save({"g1": g1.state_dict(), "g2": g2.state_dict(), "gb": gb.state_dict(), "b2": b2.detach(), "enc": ENC, "H": H, "H2": H2}, out.replace(".json", "_g.pt"))
print("done | final innate accuracy %.4f | g-net params %d | compression %.0fx | %.0fs" % (log[-1]["acc_innate"], g_params, P_PARAMS / g_params, time.time() - t0), flush=True)
