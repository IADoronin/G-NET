import sys
import torch
from wsreg.data.image_classification import load_data
from wsreg.models.weight_mlp import N_PARAMS
from wsreg.regularizers.fnet import InvariantF
from wsreg.tasks.classifier_training import N_TRAIN_POS, train_classifiers

data_path = sys.argv[1]
d = load_data(data_path)
fz = torch.load(sys.argv[2] if len(sys.argv) > 2 else "runs/f_inv.pt")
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


def reg_proj(P):
    z = model(P) - center
    res = z - (z @ Vr) @ Vr.t()
    return (res ** 2).sum(1)


def reg_kde(P):
    z = model(P)
    d2 = torch.cdist(z, Zz) ** 2
    return -torch.logsumexp(-d2 / (2 * sigma ** 2), dim=1)


def reg_r1(P):
    z = model(P)
    return ((z - z.mean(0, keepdim=True)) ** 2).sum(1).mean().expand(P.shape[0])


def reg_l2(P):
    return (P ** 2).sum(1) / N_PARAMS


zv = torch.load("runs/zoo_val.pt")
with torch.no_grad():
    Zv = model(zv["P"])
tasks_v = zv["task"]
uniq = tasks_v.unique()
proto = torch.stack([Zv[tasks_v == t].mean(0) for t in uniq])
proto = torch.nn.functional.normalize(proto, dim=1)

perm_bg = torch.randperm(964, generator=torch.Generator().manual_seed(1))
xb, yb = d["x_bg"], d["y_bg"]
train_mask = torch.zeros(xb.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (yb == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
neg_pool = xb[train_mask & torch.isin(yb, perm_bg[:300])]
chars = perm_bg[300:310].tolist()
configs = [("b0", None, 0), ("r1:100", reg_r1, 100)]
stats = {c[0]: {"cos_own": [], "rank": [], "resid": [], "nll": []} for c in configs}
for c in chars:
    xc = xb[yb == c]
    egen = torch.Generator().manual_seed(c)
    order = torch.randperm(20, generator=egen)
    x_pos = xc[order[:2]]
    ti = int((uniq == c).nonzero())
    for name, rf, lam in configs:
        P = train_classifiers(x_pos, neg_pool, 4, seed=c, steps=200, reg_fn=rf, lam=lam)
        with torch.no_grad():
            z = model(P)
            sims = z @ proto.t()
            cos_own = sims[:, ti]
            rank = (sims > cos_own.unsqueeze(1)).sum(1).float() + 1
            stats[name]["cos_own"] += cos_own.tolist()
            stats[name]["rank"] += rank.tolist()
            stats[name]["resid"] += reg_proj(P).tolist()
            stats[name]["nll"] += reg_kde(P).tolist()
with torch.no_grad():
    zoo_resid = reg_proj(zv["P"][:200]).mean()
    zoo_nll = reg_kde(zv["P"][:200]).mean()
print("16-shot zoo nets (val): proj residual %.4f, kde nll %.2f" % (zoo_resid, zoo_nll))
for name in stats:
    s = stats[name]
    t = lambda k: torch.tensor(s[k])
    print("%-12s cos to own task proto %.3f | rank of own task among 40: mean %.2f top1 %.2f | proj residual %.4f | kde nll %.2f" % (
        name, t("cos_own").mean(), t("rank").mean(), (t("rank") == 1).float().mean(), t("resid").mean(), t("nll").mean()))
