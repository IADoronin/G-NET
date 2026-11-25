import sys
import json
import torch
from wsreg.data.image_classification import load_data
from wsreg.models.weight_mlp import N_PARAMS, init_params
from wsreg.regularizers.fnet import InvariantF
from wsreg.tasks.classifier_training import N_TRAIN_POS, eval_classifiers, train_classifiers

data_path = sys.argv[1]
n_chars = int(sys.argv[2])
out = sys.argv[3]
K = 4
STEPS = 200

d = load_data(data_path)
fz = torch.load("runs/f_inv.pt")
model = InvariantF(h=fz.get("h", 16), emb=fz.get("emb", 32))
model.load_state_dict(fz["state"])
model.eval()
for q in model.parameters():
    q.requires_grad_(False)
Zz = fz["Z_train"]
center = Zz.mean(0)
U, S, V = torch.linalg.svd(Zz - center, full_matrices=False)
V = V.t()
var = S ** 2 / (S ** 2).sum()
r = int((var.cumsum(0) < 0.9).sum()) + 1
Vr = V[:, :r]
d_nn = torch.cdist(Zz[:2000], Zz[:2000])
d_nn.fill_diagonal_(10)
sigma = float(d_nn.min(1).values.median())
bb = torch.load("runs/backbone.pt")


def reg_proj(P):
    z = model(P) - center
    res = z - (z @ Vr) @ Vr.t()
    return (res ** 2).sum(1)


def reg_kde(P):
    z = model(P)
    return -torch.logsumexp(-(torch.cdist(z, Zz) ** 2) / (2 * sigma ** 2), dim=1)


def reg_r1(P):
    z = model(P)
    return ((z - z.mean(0, keepdim=True)) ** 2).sum(1).mean().expand(P.shape[0])


def reg_l2(P):
    return (P ** 2).sum(1) / N_PARAMS


perm_bg = torch.randperm(964, generator=torch.Generator().manual_seed(1))
perm_ev = torch.randperm(659, generator=torch.Generator().manual_seed(2))
xb, yb = d["x_bg"], d["y_bg"]
train_mask = torch.zeros(xb.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (yb == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
neg_pool = xb[train_mask & torch.isin(yb, perm_bg[:300])]
x, y = d["x_ev"], d["y_ev"]
chars = perm_ev[:n_chars].tolist()
pre = torch.cat([bb["W1"].flatten(), bb["b1"], bb["W2"].flatten(), bb["b2"]])

configs = [("b0", None, 0), ("l2:300", reg_l2, 300), ("r1:100", reg_r1, 100), ("r2proj:100", reg_proj, 100), ("r2kde:10", reg_kde, 10), ("b3head", None, 0)]
curves = {c[0]: [] for c in configs}
regvals = {c[0]: [] for c in configs}
for c in chars:
    xc = x[y == c]
    seed = 100000 + c * 100
    egen = torch.Generator().manual_seed(seed)
    order = torch.randperm(xc.shape[0], generator=egen)
    x_pos = xc[order[:2]]
    x_pos_test = xc[order[2:]]
    xneg_all = x[y != c]
    x_neg_test = xneg_all[torch.randperm(xneg_all.shape[0], generator=egen)[:1000]]
    for name, rf, lam in configs:
        init, gm = None, None
        if name == "b3head":
            init = init_params(K, torch.Generator().manual_seed(seed))
            init[:, :pre.numel()] = pre
            gm = torch.ones(N_PARAMS)
            gm[:pre.numel()] = 0
        P, trace = train_classifiers(x_pos, neg_pool, K, seed=seed, steps=STEPS + 1, init=init, reg_fn=rf, lam=lam, grad_mask=gm, return_trace=True)
        aucs = [sum(eval_classifiers(Pt, x_pos_test, x_neg_test)) / K for Pt in trace]
        curves[name].append(aucs)
        with torch.no_grad():
            regvals[name].append([float(reg_proj(Pt).mean()) for Pt in trace])
    print(c, {n: "%.3f" % curves[n][-1][-1] for n in curves}, flush=True)
json.dump({"steps": list(range(0, STEPS + 1, 20)), "curves": curves, "proj_residual": regvals, "chars": chars}, open(out, "w"))
