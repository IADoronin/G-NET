import sys
import os
import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from wsreg.data.image_classification import load_data, random_shift
from wsreg.models.weight_mlp import D_IN, H1, H2
from wsreg.tasks.classifier_training import N_TRAIN_POS

ENC = sys.argv[1]
GH = int(sys.argv[2])
GH2 = int(sys.argv[3])
out = sys.argv[4]
ITERS = int(sys.argv[5]) if len(sys.argv) > 5 else 300
P_STEPS = 19
BATCH = 128
G_STEPS = 300
G_BATCH = 8192
LAM = 20.0
NC = 300
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

d = load_data("/home/claude/data/omniglot28.pt")
x, y = d["x_bg"], d["y_bg"]
perm = torch.randperm(964, generator=torch.Generator().manual_seed(1))
ids = perm[:NC]
train_mask = torch.zeros(x.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (y == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
sel = train_mask & torch.isin(y, ids)
remap = torch.full((964,), -1, dtype=torch.long)
remap[ids] = torch.arange(NC)
xt, yt = x[sel], remap[y[sel]]
sel_te = (~train_mask) & torch.isin(y, ids)
xte, yte = x[sel_te].reshape(-1, D_IN), remap[y[sel_te]]
xt_flat = xt.reshape(-1, D_IN)


from wsreg.models.gb import features, GNet
feat_w1, feat_w2, e_n1, e_n2 = features(ENC)


g1 = GNet(feat_w1.shape[1], GH, GH2)
g2 = GNet(feat_w2.shape[1], GH, GH2)
gb1 = GNet(e_n1.shape[1], 5)
gb2 = GNet(e_n2.shape[1], 5)
gnets = [g1, g2, gb1, gb2]
g_params = sum(p.numel() for g in gnets for p in g.parameters())
body = H1 * D_IN + H1 + H2 * H1 + H2
print("enc %s | g-nets W1 %d, W2 %d, b1 %d, b2 %d = %d params | body (W1,b1,W2,b2) %d params | compression %.1fx | head %d params uncompressed" % (
    ENC, *[sum(p.numel() for p in g.parameters()) for g in gnets], g_params, body, body / g_params, NC * H2 + NC), flush=True)
opt_g = torch.optim.Adam([p for g in gnets for p in g.parameters()], lr=1e-3)

net = nn.Sequential(nn.Linear(D_IN, H1), nn.ReLU(), nn.Linear(H1, H2), nn.ReLU(), nn.Linear(H2, NC))
opt_p = torch.optim.Adam(net.parameters(), lr=1e-3)


def run_net(z, W1, B1, W2, B2):
    h = Fn.relu(z @ W1.t() + B1)
    h = Fn.relu(h @ W2.t() + B2)
    return net[4](h)


def auroc_macro(prob, lab):
    r = prob.argsort(0).argsort(0).float() + 1
    s = 0.0
    for c in range(prob.shape[1]):
        m = lab == c
        npos = float(m.sum())
        nneg = prob.shape[0] - npos
        s += (float(r[m, c].sum()) - npos * (npos + 1) / 2) / (npos * nneg)
    return s / prob.shape[1]


@torch.no_grad()
def metrics(W1, B1, W2, B2):
    lt = run_net(xt_flat, W1, B1, W2, B2)
    lv = run_net(xte, W1, B1, W2, B2)
    return {"train_loss": float(Fn.cross_entropy(lt, yt)), "val_loss": float(Fn.cross_entropy(lv, yte)),
            "train_acc": float((lt.argmax(1) == yt).float().mean()), "acc": float((lv.argmax(1) == yte).float().mean()),
            "auroc": auroc_macro(torch.softmax(lv, 1), yte)}


@torch.no_grad()
def decode():
    return g1(feat_w1).view(H1, D_IN), gb1(e_n1), g2(feat_w2).view(H2, H1), gb2(e_n2)


gen = torch.Generator().manual_seed(3)
log = []
t0 = time.time()
start = 0
ckpt = out.replace(".json", "_ckpt.pt")
if os.path.exists(ckpt):
    ck = torch.load(ckpt)
    net.load_state_dict(ck["net"])
    for g, s in zip(gnets, ck["gnets"]):
        g.load_state_dict(s)
    opt_p.load_state_dict(ck["opt_p"])
    opt_g.load_state_dict(ck["opt_g"])
    gen.set_state(ck["gen"])
    log = ck["log"]
    start = ck["iter"] + 1
    print("resumed from iteration", start, flush=True)
order = torch.randperm(xt.shape[0], generator=gen)
ptr = 0
for n in range(start, ITERS):
    for _ in range(P_STEPS):
        if ptr + BATCH > xt.shape[0]:
            order = torch.randperm(xt.shape[0], generator=gen)
            ptr = 0
        idx = order[ptr:ptr + BATCH]
        ptr += BATCH
        xb = random_shift(xt[idx], gen).reshape(-1, D_IN)
        loss = Fn.cross_entropy(net(xb), yt[idx])
        opt_p.zero_grad()
        loss.backward()
        opt_p.step()
    W1, B1 = net[0].weight.detach(), net[0].bias.detach()
    W2, B2 = net[2].weight.detach(), net[2].bias.detach()
    m_tr = metrics(W1, B1, W2, B2)
    t1, t2 = W1.reshape(-1), W2.reshape(-1)
    for _ in range(G_STEPS):
        bi = torch.randint(0, t1.shape[0], (G_BATCH,), generator=gen)
        l = Fn.mse_loss(g1(feat_w1[bi]), t1[bi]) + Fn.mse_loss(g2(feat_w2), t2) + Fn.mse_loss(gb1(e_n1), B1) + Fn.mse_loss(gb2(e_n2), B2)
        opt_g.zero_grad()
        l.backward()
        opt_g.step()
    G1, Gb1, G2, Gb2 = decode()
    rel1 = float(((G1 - W1) ** 2).sum() / (W1 ** 2).sum())
    rel2 = float(((G2 - W2) ** 2).sum() / (W2 ** 2).sum())
    m_in = metrics(G1, Gb1, G2, Gb2)
    eps = math.exp(-n / LAM)
    with torch.no_grad():
        net[0].weight.copy_(G1 + eps * (W1 - G1))
        net[0].bias.copy_(Gb1 + eps * (B1 - Gb1))
        net[2].weight.copy_(G2 + eps * (W2 - G2))
        net[2].bias.copy_(Gb2 + eps * (B2 - Gb2))
    log.append({"iter": n, "trained": m_tr, "innate": m_in, "rel_err_w1": rel1, "rel_err_w2": rel2, "eps": eps})
    if n % 10 == 0 or n == ITERS - 1:
        print("iter %d | trained: val acc %.3f auroc %.4f | innate: train loss %.3f val loss %.3f val acc %.3f auroc %.4f | W1 rel err %.3f W2 %.3f | t %.0fs" % (
            n, m_tr["acc"], m_tr["auroc"], m_in["train_loss"], m_in["val_loss"], m_in["acc"], m_in["auroc"], rel1, rel2, time.time() - t0), flush=True)
        json.dump({"enc": ENC, "GH": GH, "GH2": GH2, "g_params": g_params, "body_params": body, "log": log}, open(out, "w"))
        torch.save({"net": net.state_dict(), "gnets": [g.state_dict() for g in gnets], "opt_p": opt_p.state_dict(), "opt_g": opt_g.state_dict(),
                    "gen": gen.get_state(), "log": log, "iter": n}, ckpt)
G1, Gb1, G2, Gb2 = decode()
torch.save({"W1": G1, "b1": Gb1, "W2": G2, "b2": Gb2, "gnets": [g.state_dict() for g in gnets], "enc": ENC, "GH": GH, "GH2": GH2, "g_params": g_params},
           out.replace(".json", "_body.pt"))
print("done | innate val acc %.3f | g params %d | compression %.1fx | %.0fs" % (log[-1]["innate"]["acc"], g_params, body / g_params, time.time() - t0), flush=True)
