import sys
import json
import time
import torch
from wsreg.data.image_classification import load_data
from wsreg.models.weight_mlp import N_PARAMS
from wsreg.regularizers.fnet import InvariantF, PlainF
from wsreg.tasks.classifier_training import eval_classifiers, N_TRAIN_POS, train_classifiers

data_path = sys.argv[1]
zoo_path = sys.argv[2]
f_path = sys.argv[3]
mode = sys.argv[4]
n_chars = int(sys.argv[5])
n_episodes = int(sys.argv[6])
methods = sys.argv[7].split(",")
out = sys.argv[8]
K = 4
STEPS = 200

d = load_data(data_path)
zoo = torch.load(zoo_path)
fz = torch.load(f_path)
model = InvariantF(h=fz.get("h", 16), emb=fz.get("emb", 32)) if fz["kind"] == "inv" else PlainF()
model.load_state_dict(fz["state"])
model.eval()
for q in model.parameters():
    q.requires_grad_(False)
mu, sd = fz["mu"], fz["sd"]


def embed(p):
    if fz["kind"] == "plain":
        return model((p - mu) / sd)
    return model(p)


Zz = fz["Z_train"]
d_nn = torch.cdist(Zz[:2000], Zz[:2000])
d_nn.fill_diagonal_(10)
sigma = float(d_nn.min(1).values.median())
center = Zz.mean(0)
U, S, V = torch.linalg.svd(Zz - center, full_matrices=False); V = V.t()
var = S ** 2 / (S ** 2).sum()
r = int((var.cumsum(0) < 0.9).sum()) + 1
Vr = V[:, :r]
print("sigma %.3f, pca rank for 90%% var: %d" % (sigma, r), flush=True)

perm_bg = torch.randperm(964, generator=torch.Generator().manual_seed(1))
perm_ev = torch.randperm(659, generator=torch.Generator().manual_seed(2))
xb, yb = d["x_bg"], d["y_bg"]
train_mask_bg = torch.zeros(xb.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (yb == c).nonzero().squeeze(1)
    train_mask_bg[idx[:N_TRAIN_POS]] = True
pool_ids = perm_bg[:300]
neg_pool = xb[train_mask_bg & torch.isin(yb, pool_ids)]

if mode == "val":
    x, y = xb, yb
    chars = perm_bg[300:300 + n_chars].tolist()
    unseen_ids = perm_bg[300:]
else:
    x, y = d["x_ev"], d["y_ev"]
    chars = perm_ev[:n_chars].tolist()
    unseen_ids = perm_ev[40:350]
    if mode == "test_unseen":
        neg_ids = perm_ev[350:]
        neg_pool = x[torch.isin(y, neg_ids)]
alpha_of = {}
if mode == "test_unseen":
    for c in range(659):
        alpha_of[c] = d["names_ev"][c].split("/")[0]

zoo_P = zoo["P"]
zoo_mean = zoo_P.mean(0, keepdim=True)
import os
bb = torch.load("runs/backbone.pt") if os.path.exists("runs/backbone.pt") else None
from wsreg.models.weight_mlp import SHAPES, init_params


def backbone_init(gen):
    P = init_params(K, gen)
    pre = torch.cat([bb["W1"].flatten(), bb["b1"], bb["W2"].flatten(), bb["b2"]])
    P[:, :pre.numel()] = pre
    return P, pre.numel()


def make_reg(name):
    if name.startswith("r1"):
        def reg(P):
            z = embed(P)
            return ((z - z.mean(0, keepdim=True)) ** 2).sum(1).mean().expand(P.shape[0])
        return reg
    if name.startswith("r2kde"):
        def reg(P):
            z = embed(P)
            d2 = torch.cdist(z, Zz) ** 2
            return -torch.logsumexp(-d2 / (2 * sigma ** 2), dim=1)
        return reg
    if name.startswith("r2proj"):
        def reg(P):
            z = embed(P) - center
            res = z - (z @ Vr) @ Vr.t()
            return (res ** 2).sum(1)
        return reg
    if name.startswith("l2"):
        def reg(P):
            return (P ** 2).sum(1) / N_PARAMS
        return reg
    return None


def parse(m):
    parts = m.split(":")
    name = parts[0]
    lam = float(parts[1]) if len(parts) > 1 else 0.0
    return name, lam


results = {m: [] for m in methods}
results_hard = {m: [] for m in methods}
gen = torch.Generator().manual_seed(7)
t0 = time.time()
for ci, c in enumerate(chars):
    xc = x[y == c]
    xneg_all = x[torch.isin(y, unseen_ids) & (y != c)]
    if mode == "test_unseen":
        same_alpha = torch.tensor([alpha_of[int(t)] == alpha_of[c] for t in y])
        xneg_hard = x[same_alpha & (y != c)]
    for e in range(n_episodes):
        seed = 100000 + c * 100 + e
        egen = torch.Generator().manual_seed(seed)
        order = torch.randperm(xc.shape[0], generator=egen)
        x_pos = xc[order[:2]]
        x_pos_test = xc[order[2:]]
        x_neg_test = xneg_all[torch.randperm(xneg_all.shape[0], generator=egen)[:1000]]
        for m in methods:
            name, lam = parse(m)
            init = None
            if name == "zooinit":
                init = zoo_P[torch.randint(0, zoo_P.shape[0], (K,), generator=gen)]
            if name == "zoomean":
                init = zoo_mean.expand(K, -1) + torch.randn(K, N_PARAMS, generator=gen) * 0.01 * zoo_P.std()
            gm = None
            if name in ("b3full", "b3head"):
                init, npre = backbone_init(gen)
                if name == "b3head":
                    gm = torch.ones(N_PARAMS)
                    gm[:npre] = 0
            P = train_classifiers(x_pos, neg_pool, K, seed=seed, steps=STEPS, init=init, reg_fn=make_reg(name), lam=lam, grad_mask=gm)
            aucs = eval_classifiers(P, x_pos_test, x_neg_test)
            results[m].append(sum(aucs) / len(aucs))
            if mode == "test_unseen":
                ah = eval_classifiers(P, x_pos_test, xneg_hard)
                results_hard[m].append(sum(ah) / len(ah))
    if ci % 5 == 0:
        print(ci, c, {m: "%.3f" % (sum(v) / len(v)) for m, v in results.items()}, "t %.0fs" % (time.time() - t0), flush=True)

summary = {}
for m, v in results.items():
    t = torch.tensor(v)
    summary[m] = {"mean": float(t.mean()), "ci95": float(1.96 * t.std() / len(t) ** 0.5), "n": len(v)}
    print(m, "AUROC %.4f +- %.4f (n=%d)" % (summary[m]["mean"], summary[m]["ci95"], len(v)))
if mode == "test_unseen":
    for m, v in results_hard.items():
        t = torch.tensor(v)
        summary[m + "_hard"] = {"mean": float(t.mean()), "ci95": float(1.96 * t.std() / len(t) ** 0.5), "n": len(v)}
        print(m, "HARD (same alphabet) AUROC %.4f +- %.4f" % (summary[m + "_hard"]["mean"], summary[m + "_hard"]["ci95"]))
json.dump({"summary": summary, "raw": results, "raw_hard": results_hard, "chars": chars, "mode": mode}, open(out, "w"))
