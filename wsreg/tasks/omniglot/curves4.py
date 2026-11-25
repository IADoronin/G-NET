import sys
import json
import time
import torch
import torch.nn.functional as Fn
from wsreg.data.augmentations import handwriting_aug
from wsreg.data.image_classification import load_data, random_shift
from wsreg.models.weight_mlp import D_IN, H1, H2, N_PARAMS, forward, init_params, unflatten
from wsreg.regularizers.fdet import DetF, gn_project, load_detector
from wsreg.tasks.classifier_training import auroc
DROP_P = 0.3

data_path = sys.argv[1]
methods = sys.argv[2].split(",")
out = sys.argv[3]
NPOS = int(sys.argv[4])
n_chars = int(sys.argv[5]) if len(sys.argv) > 5 else 40
offset = int(sys.argv[6]) if len(sys.argv) > 6 else 0
STEPS = int(__import__('os').environ.get('STEPS', '600'))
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
for c in perm_ev[offset:offset + n_chars].tolist():
    for e in range(int(__import__('os').environ.get('EPC', '2'))):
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
    return load_detector(path)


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


def forward_drop(p, x, gen, DROP_P):
    w = unflatten(p)
    h = Fn.relu(x @ w["W1"].transpose(-1, -2) + w["b1"].unsqueeze(-2))
    h = h * (torch.rand(h.shape, generator=gen) >= DROP_P).float() / (1 - DROP_P)
    h = Fn.relu(h @ w["W2"].transpose(-1, -2) + w["b2"].unsqueeze(-2))
    h = h * (torch.rand(h.shape, generator=gen) >= DROP_P).float() / (1 - DROP_P)
    return (h @ w["W3"].transpose(-1, -2) + w["b3"].unsqueeze(-2)).squeeze(-1)


def run(method_full):
    parts = method_full.split("+")
    method, use_aug = parts[0], "aug" in parts[1:]
    dps = [q for q in parts[1:] if q.startswith("drop")]
    use_drop = len(dps) > 0
    drop_p = float(dps[0][4:]) if use_drop and len(dps[0]) > 4 else 0.3
    init = torch.stack([init_params(K, torch.Generator().manual_seed(ep["seed"])) for ep in eps])
    gm, lam, Fm = None, 0.0, None
    if method == "b3head":
        init[:, :, :pre.numel()] = pre
        gm = torch.ones(N_PARAMS)
        gm[:pre.numel()] = 0
    if method == "b3full":
        init[:, :, :pre.numel()] = pre
    if method.startswith("gbhead:") or method.startswith("gbfull:"):
        pg = load_body(method.split(":", 1)[1])
        init[:, :, :pg.numel()] = pg
        if method.startswith("gbhead:"):
            gm = torch.ones(N_PARAMS)
            gm[:pg.numel()] = 0
    if method.startswith("gbz:"):
        return run_gbz(method_full, init, use_aug)
    if method.startswith("l2:"):
        lam = float(method.split(":")[1])
    proj_once = False
    if method.startswith("proj:"):
        Fm = load_F(method.split(":", 1)[1])
    if method.startswith("proj1:"):
        Fm = load_F(method.split(":", 1)[1])
        proj_once = True
    P = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([P], lr=3e-3)
    g = torch.Generator().manual_seed(77)
    curve = {"step": [], "train_auc": [], "val_auc": [], "train_bce": [], "val_bce": [], "batch_loss": [], "pre_val_auc": [], "pre_train_auc": [], "proj_rank_corr": [], "proj_F_before": [], "proj_F_after": [], "proj_rel_step": []}
    t0 = time.time()

    def record(t, bl):
        r = evaluate(P.detach())
        for fk, fm in WATCH.items():
            with torch.no_grad():
                curve.setdefault("Fnorm:" + fk, []).append(fm(P.detach().view(-1, N_PARAMS)).norm(dim=1).view(E, K).mean(1).tolist())
        curve["step"].append(t)
        for k in r:
            curve[k].append(r[k])
        curve["batch_loss"].append(bl)

    record(0, None)
    for t in range(1, STEPS + 1):
        idx = torch.randint(0, neg_pool.shape[0], (N_NEG,), generator=g)
        xb = torch.cat([Xpos, neg_pool[idx].unsqueeze(0).expand(E, -1, -1, -1)], 1)
        if use_aug:
            xb = handwriting_aug(xb.reshape(-1, 28, 28), g).view(E, NPOS + N_NEG, D_IN)
        else:
            xb = random_shift(xb.reshape(-1, 28, 28), g).view(E, NPOS + N_NEG, D_IN)
        lg = forward_drop(P, xb.unsqueeze(1), g, drop_p) if use_drop else forward(P, xb.unsqueeze(1))
        l = (Fn.binary_cross_entropy_with_logits(lg, yb.expand_as(lg), reduction="none") * w).sum(-1) / w.sum()
        tot = l.sum()
        if lam > 0:
            tot = tot + lam * ((P ** 2).sum(-1) / N_PARAMS).sum()
        opt.zero_grad()
        tot.backward()
        if gm is not None:
            P.grad.mul_(gm)
        opt.step()
        if Fm is not None and (not proj_once or t == 1):
            if t % EVAL_EVERY == 0:
                rp = evaluate(P.detach())
                curve["pre_val_auc"].append(rp["val_auc"])
                curve["pre_train_auc"].append(rp["train_auc"])
                with torch.no_grad():
                    lp0 = forward(P.detach(), Xtest).flatten(2)
                    ln0 = forward(P.detach(), Xneg_va).flatten(2)
            Pflat = P.detach().view(-1, N_PARAMS)
            parts = [gn_project(Fm, Pflat[i:i + 64], iters=CG) for i in range(0, Pflat.shape[0], 64)]
            Pn, rb, ra, rel = [torch.cat([q[j] for q in parts]) for j in range(4)]
            with torch.no_grad():
                P.copy_(Pn.view(E, K, N_PARAMS))
            if t % EVAL_EVERY == 0:
                with torch.no_grad():
                    a0 = torch.cat([lp0, ln0], 2)
                    a1 = torch.cat([forward(P.detach(), Xtest).flatten(2), forward(P.detach(), Xneg_va).flatten(2)], 2)
                    r0 = a0.argsort(-1).argsort(-1).float()
                    r1 = a1.argsort(-1).argsort(-1).float()
                    r0 = r0 - r0.mean(-1, keepdim=True)
                    r1 = r1 - r1.mean(-1, keepdim=True)
                    rho = (r0 * r1).sum(-1) / (r0.norm(dim=-1) * r1.norm(dim=-1))
                curve["proj_rank_corr"].append(rho.mean(1).tolist())
                curve["proj_F_before"].append(float(rb.mean()))
                curve["proj_F_after"].append(float(ra.mean()))
                curve["proj_rel_step"].append(float(rel.mean()))
        if t % EVAL_EVERY == 0:
            record(t, float(l.detach().mean()))
    if os.environ.get("SAVEP"):
        torch.save(P.detach().half(), out.replace(".json", "_P_%s.pt" % method_full.replace("/", "_").replace(":", "_")))
    print("%-24s npos %d | train AUROC %.4f val AUROC %.4f | train BCE %.4f val BCE %.4f | %.0fs" % (
        method_full, NPOS, sum(curve["train_auc"][-1]) / E, sum(curve["val_auc"][-1]) / E,
        sum(curve["train_bce"][-1]) / E, sum(curve["val_bce"][-1]) / E, time.time() - t0), flush=True)
    return curve


def run_gbz(method_full, init, use_aug):
    path = method_full.split("+")[0].split(":", 1)[1]
    LR_TH = float(os.environ.get("GBZ_LR", "1e-3"))
    CH = 4
    z = torch.load(path)
    gn = build_gnets(z["enc"], z["GH"], z["GH2"])
    for m_, s_ in zip(gn, z["gnets"]):
        m_.load_state_dict(s_)
    e_pix, e_n1, e_n2 = encodings(z["enc"])
    theta = [t.view(E, K, *t.shape[1:]).clone().requires_grad_(True) for t in stack_params(gn, E * K)]
    nb = H1 * D_IN + H1 + H2 * H1 + H2
    head = init[:, :, nb:].clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": theta, "lr": LR_TH}, {"params": [head], "lr": 3e-3}])
    g = torch.Generator().manual_seed(77)
    curve = {"step": [], "train_auc": [], "val_auc": [], "train_bce": [], "val_bce": [], "batch_loss": [], "body_rel_change": []}
    t0 = time.time()
    def assemble(e0, e1):
        th = [t[e0:e1].reshape((e1 - e0) * K, *t.shape[2:]) for t in theta]
        W1, B1, W2, B2 = factor_decode(th, e_pix, e_n1, e_n2)
        bd = torch.cat([W1.reshape(W1.shape[0], -1), B1, W2.reshape(W2.shape[0], -1), B2], 1).view(e1 - e0, K, nb)
        return torch.cat([bd, head[e0:e1]], 2)

    def full_P():
        with torch.no_grad():
            return torch.cat([assemble(e0, min(e0 + CH, E)) for e0 in range(0, E, CH)], 0)

    def record(t, bl):
        Pf = full_P()
        r = evaluate(Pf)
        curve["step"].append(t)
        for k in r:
            curve[k].append(r[k])
        curve["batch_loss"].append(bl)
        bd = Pf[:, :, :nb].reshape(E * K, nb)
        curve["body_rel_change"].append(float(((bd - body0) ** 2).sum(1).div((body0 ** 2).sum(1)).sqrt().mean()))

    body0 = full_P()[:, :, :nb].reshape(E * K, nb)
    record(0, None)
    for t in range(1, STEPS + 1):
        idx = torch.randint(0, neg_pool.shape[0], (N_NEG,), generator=g)
        xb = torch.cat([Xpos, neg_pool[idx].unsqueeze(0).expand(E, -1, -1, -1)], 1)
        if use_aug:
            xb = handwriting_aug(xb.reshape(-1, 28, 28), g).view(E, NPOS + N_NEG, D_IN)
        else:
            xb = random_shift(xb.reshape(-1, 28, 28), g).view(E, NPOS + N_NEG, D_IN)
        opt.zero_grad()
        tl = 0.0
        for e0 in range(0, E, CH):
            e1 = min(e0 + CH, E)
            Pc = assemble(e0, e1)
            lg = forward(Pc, xb[e0:e1].unsqueeze(1))
            l = (Fn.binary_cross_entropy_with_logits(lg, yb.expand_as(lg), reduction="none") * w).sum(-1) / w.sum()
            l.sum().backward()
            tl += float(l.detach().sum())
        opt.step()
        if t % EVAL_EVERY == 0:
            record(t, tl / (E * K))
    print("%-24s npos %d | train AUROC %.4f val AUROC %.4f | train BCE %.4f val BCE %.4f | body change %.3f | %.0fs" % (
        method_full, NPOS, sum(curve["train_auc"][-1]) / E, sum(curve["val_auc"][-1]) / E,
        sum(curve["train_bce"][-1]) / E, sum(curve["val_bce"][-1]) / E, curve["body_rel_change"][-1], time.time() - t0), flush=True)
    return curve


import os
from wsreg.models.gb import load_body, build_gnets, encodings, stack_params, factor_decode
WATCH = {q: load_detector(q) for q in os.environ.get("FWATCH", "").split(",") if q}
res = {}
for m in methods:
    res[m] = run(m)
    json.dump({"npos": NPOS, "E": E, "curves": res}, open(out, "w"))
