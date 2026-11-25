import sys
import json
import time
import torch
import torch.nn.functional as Fn
from wsreg.data.image_classification import load_data, random_shift
from wsreg.models.weight_mlp import D_IN, N_PARAMS, forward, init_params
from wsreg.regularizers.fdet import DetF, gn_project
from wsreg.tasks.classifier_training import auroc

data_path = sys.argv[1]
methods = sys.argv[2].split(",")
out = sys.argv[3]
NPOS = int(sys.argv[4])
n_chars = int(sys.argv[5]) if len(sys.argv) > 5 else 40
STEPS = 600
EVAL_EVERY = 20
K = 4
N_NEG = 128
CG = 4

d = load_data(data_path)
perm_ev = torch.randperm(659, generator=torch.Generator().manual_seed(2))
x, y, names = d["x_ev"], d["y_ev"], d["names_ev"]
neg_pool = x[torch.isin(y, perm_ev[350:])]
unseen = perm_ev[40:350]
eps = []
for c in perm_ev[:n_chars].tolist():
    for e in range(2):
        seed = 100000 + c * 100 + e
        egen = torch.Generator().manual_seed(seed)
        xc = x[y == c]
        order = torch.randperm(xc.shape[0], generator=egen)
        xneg_all = x[torch.isin(y, unseen) & (y != c)]
        x_neg = xneg_all[torch.randperm(xneg_all.shape[0], generator=egen)[:1000]]
        eps.append({"seed": seed, "pos": xc[order[:NPOS]], "test": xc[order[NPOS:]], "neg": x_neg})
E = len(eps)
Xpos = torch.stack([ep["pos"] for ep in eps])
Xtest = torch.stack([ep["test"] for ep in eps]).view(E, 1, -1, D_IN)
Xneg_va = torch.stack([ep["neg"] for ep in eps]).view(E, 1, -1, D_IN)
Xneg_tr = neg_pool[torch.randperm(neg_pool.shape[0], generator=torch.Generator().manual_seed(123))[:1000]].view(-1, D_IN)
bb = torch.load("runs/backbone.pt")
pre = torch.cat([bb["W1"].flatten(), bb["b1"], bb["W2"].flatten(), bb["b2"]])
yb = torch.cat([torch.ones(NPOS), torch.zeros(N_NEG)])
w = torch.where(yb > 0.5, torch.full_like(yb, N_NEG / NPOS), torch.ones_like(yb))


def load_F(path):
    fz = torch.load(path)
    m = DetF(fz["d"], h=fz.get("h", 64))
    m.load_state_dict(fz["state"])
    m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


@torch.no_grad()
def evaluate(P):
    res = {}
    for split, lp, ln in [("train", forward(P, Xpos.view(E, 1, NPOS, D_IN)), forward(P, Xneg_tr)),
                          ("val", forward(P, Xtest), forward(P, Xneg_va))]:
        bce = 0.5 * (Fn.softplus(-lp).mean((1, 2)) + Fn.softplus(ln).mean((1, 2)))
        mp, mn = lp.mean(1), ln.mean(1)
        lab = torch.cat([torch.ones(mp.shape[1]), torch.zeros(mn.shape[1])])
        aucs = [auroc(torch.cat([mp[i], mn[i]]), lab) for i in range(E)]
        res[split + "_auc"] = aucs
        res[split + "_bce"] = bce.tolist()
    return res


def run(method):
    init = torch.stack([init_params(K, torch.Generator().manual_seed(ep["seed"])) for ep in eps])
    gm, lam, Fm = None, 0.0, None
    if method == "b3head":
        init[:, :, :pre.numel()] = pre
        gm = torch.ones(N_PARAMS)
        gm[:pre.numel()] = 0
    if method.startswith("l2:"):
        lam = float(method.split(":")[1])
    if method.startswith("proj:"):
        Fm = load_F(method.split(":", 1)[1])
    P = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([P], lr=3e-3)
    g = torch.Generator().manual_seed(77)
    curve = {"step": [], "train_auc": [], "val_auc": [], "train_bce": [], "val_bce": [], "batch_loss": []}
    t0 = time.time()

    def record(t, bl):
        r = evaluate(P.detach())
        curve["step"].append(t)
        for k in r:
            curve[k].append(r[k])
        curve["batch_loss"].append(bl)

    record(0, None)
    for t in range(1, STEPS + 1):
        idx = torch.randint(0, neg_pool.shape[0], (N_NEG,), generator=g)
        xb = torch.cat([Xpos, neg_pool[idx].unsqueeze(0).expand(E, -1, -1, -1)], 1)
        xb = random_shift(xb.reshape(-1, 28, 28), g).view(E, NPOS + N_NEG, D_IN)
        lg = forward(P, xb.unsqueeze(1))
        l = (Fn.binary_cross_entropy_with_logits(lg, yb.expand_as(lg), reduction="none") * w).sum(-1) / w.sum()
        tot = l.sum()
        if lam > 0:
            tot = tot + lam * ((P ** 2).sum(-1) / N_PARAMS).sum()
        opt.zero_grad()
        tot.backward()
        if gm is not None:
            P.grad.mul_(gm)
        opt.step()
        if Fm is not None:
            Pn, rb, ra, rel = gn_project(Fm, P.detach().view(-1, N_PARAMS), iters=CG)
            with torch.no_grad():
                P.copy_(Pn.view(E, K, N_PARAMS))
        if t % EVAL_EVERY == 0:
            record(t, float(l.detach().mean()))
    print("%-24s npos %d | train AUROC %.4f val AUROC %.4f | train BCE %.4f val BCE %.4f | %.0fs" % (
        method, NPOS, sum(curve["train_auc"][-1]) / E, sum(curve["val_auc"][-1]) / E,
        sum(curve["train_bce"][-1]) / E, sum(curve["val_bce"][-1]) / E, time.time() - t0), flush=True)
    return curve


res = {}
for m in methods:
    res[m] = run(m)
    json.dump({"npos": NPOS, "E": E, "curves": res}, open(out, "w"))
