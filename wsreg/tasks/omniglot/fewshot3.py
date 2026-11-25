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
n_chars = int(sys.argv[4]) if len(sys.argv) > 4 else 40
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 200
NPOS = int(sys.argv[6]) if len(sys.argv) > 6 else 2
K = 4
N_NEG = 128
CG = 4

d = load_data(data_path)
perm_ev = torch.randperm(659, generator=torch.Generator().manual_seed(2))
x, y, names = d["x_ev"], d["y_ev"], d["names_ev"]
neg_pool = x[torch.isin(y, perm_ev[350:])]
unseen = perm_ev[40:350]
alph = sorted(set(n.split("/")[0] for n in names))
aid = torch.tensor([alph.index(n.split("/")[0]) for n in names])
eps = []
for c in perm_ev[:n_chars].tolist():
    for e in range(2):
        seed = 100000 + c * 100 + e
        egen = torch.Generator().manual_seed(seed)
        xc = x[y == c]
        order = torch.randperm(xc.shape[0], generator=egen)
        xneg_all = x[torch.isin(y, unseen) & (y != c)]
        x_neg = xneg_all[torch.randperm(xneg_all.shape[0], generator=egen)[:1000]]
        x_hard = x[(aid[y] == aid[c]) & (y != c)]
        eps.append({"c": c, "seed": seed, "pos": xc[order[:NPOS]], "test": xc[order[NPOS:]], "neg": x_neg, "hard": x_hard})
E = len(eps)
Xpos = torch.stack([ep["pos"] for ep in eps])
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
    trace = []
    t0 = time.time()
    for t in range(STEPS):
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
            if t % 20 == 0 or t == STEPS - 1:
                trace.append({"step": t, "F_before": float(rb.mean()), "F_after": float(ra.mean()), "rel_step": float(rel.mean())})
        if t % 50 == 0:
            print("  %s step %d bce %.4f t %.0fs" % (method, t, float(l.detach().mean()), time.time() - t0), flush=True)
    Pf = P.detach()
    a_norm, a_hard = [], []
    with torch.no_grad():
        for i, ep in enumerate(eps):
            xs = torch.cat([ep["test"], ep["neg"]]).reshape(-1, D_IN)
            lab = torch.cat([torch.ones(ep["test"].shape[0]), torch.zeros(ep["neg"].shape[0])])
            a_norm.append(auroc(forward(Pf[i], xs).mean(0), lab))
            xh = torch.cat([ep["test"], ep["hard"]]).reshape(-1, D_IN)
            labh = torch.cat([torch.ones(ep["test"].shape[0]), torch.zeros(ep["hard"].shape[0])])
            a_hard.append(auroc(forward(Pf[i], xh).mean(0), labh))
    return Pf, a_norm, a_hard, trace, time.time() - t0


res = {}
finals = {}
for m in methods:
    Pf, an, ah, tr, dt = run(m)
    finals[m] = Pf
    res[m] = {"auroc": an, "auroc_hard": ah, "trace": tr, "time": dt}
    tn, th = torch.tensor(an), torch.tensor(ah)
    print("%-28s AUROC %.4f +- %.4f | hard %.4f +- %.4f | %.0fs" % (m, tn.mean(), 1.96 * tn.std() / E ** 0.5, th.mean(), 1.96 * th.std() / E ** 0.5, dt), flush=True)
    json.dump(res, open(out, "w"))
for m in methods:
    if m.startswith("proj:"):
        Fm = load_F(m.split(":", 1)[1])
        with torch.no_grad():
            for m2 in methods:
                res[m]["F_norm_of_" + m2] = float(Fm(finals[m2].view(-1, N_PARAMS)).norm(dim=1).mean())
        print("|F| under %s of final nets:" % m, {m2: round(res[m]["F_norm_of_" + m2], 3) for m2 in methods}, flush=True)
json.dump(res, open(out, "w"))
