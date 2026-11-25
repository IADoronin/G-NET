import sys
import os
import json
import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from wsreg.data.augmentations import handwriting_aug_s as handwriting_aug
from wsreg.data.image_classification import load_data
from wsreg.models import Net

ckpt = sys.argv[1]
methods = sys.argv[2].split(",")
split = sys.argv[3]
out = sys.argv[4]
env = os.environ.get
STEPS = int(env("STEPS", "200"))
EVAL_EVERY = int(env("EVAL_EVERY", "20"))
NPA = int(env("NPA", "16"))
NNEG = int(env("NNEG", "96"))
LR_HEAD = float(env("LR_HEAD", "1e-2"))
SCALE = float(env("SCALE", "20"))
EP0, EP1 = int(env("EP0", "0")), int(env("EP1", "100000"))
torch.set_num_threads(int(env("OMP_NUM_THREADS", "1")))

z = torch.load(ckpt)
NET0 = Net(z["arch"], z["ncls"], z.get("size", 28))
NET0.load_state_dict(z["state"])
NET0.eval()
d = load_data(env("DATA", "/home/claude/data/omniglot28.pt"))
x, y, names = d["x_ev"], d["y_ev"], d["names_ev"]
S = x.shape[-1]
perm_ev = torch.randperm(659, generator=torch.Generator().manual_seed(2))
pool_ids = perm_ev[350:]
unseen = perm_ev[40:350]
chars = perm_ev[0:40].tolist() if split == "test" else perm_ev[40:60].tolist()
pool_x = x[torch.isin(y, pool_ids)]
pp = torch.randperm(len(pool_x), generator=torch.Generator().manual_seed(11))
pool_tr = pool_x[pp[: len(pp) // 2]]
pool_cal = pool_x[pp[len(pp) // 2:]]
pool_tr_eval = pool_tr[torch.randperm(len(pool_tr), generator=torch.Generator().manual_seed(123))[:1000]]

eps = []
for c in chars:
    for e in range(int(env("EPC", "2"))):
        seed = 100000 + c * 100 + e
        egen = torch.Generator().manual_seed(seed)
        xc = x[y == c]
        order = torch.randperm(xc.shape[0], generator=egen)
        xneg_all = x[torch.isin(y, unseen) & (y != c)]
        x_neg = xneg_all[torch.randperm(xneg_all.shape[0], generator=egen)[:1000]]
        eps.append({"char": c, "name": str(names[c]), "episode": e + 1, "seed": seed, "pos": xc[order[:2]], "test": xc[order[2:]], "neg": x_neg})
eps = eps[EP0:EP1]


def body_feats(body, imgs, bs=500):
    return torch.cat([body(imgs[i:i + bs].reshape(-1, 1, S, S)) for i in range(0, len(imgs), bs)])


class Head(nn.Module):
    def __init__(self, w, b):
        super().__init__()
        self.w = nn.Parameter(w.clone())
        self.b = nn.Parameter(torch.tensor(float(b)))

    def forward(self, f):
        return SCALE * (Fn.normalize(f, dim=1) @ Fn.normalize(self.w, dim=0) - self.b)


def auroc(sp, sn):
    allv = torch.cat([sp, sn])
    r = allv.argsort().argsort().float() + 1
    return float((r[: len(sp)].sum() - len(sp) * (len(sp) + 1) / 2) / (len(sp) * len(sn)))


def avg_prec(sp, sn):
    allv = torch.cat([sp, sn])
    lab = torch.cat([torch.ones(len(sp)), torch.zeros(len(sn))])
    l = lab[allv.argsort(descending=True)]
    return float(((l.cumsum(0) / torch.arange(1, len(l) + 1)) * l).sum() / l.sum())


def pr_at(f, k):
    t = f["cal_top"][k]
    tp = sum(v >= t for v in f["s_pos"])
    fp = sum(v >= t for v in f["s_neg_all"])
    return (tp / (tp + fp) if tp + fp else 0.0), tp / len(f["s_pos"])


def bce(lp, ln):
    return float(0.5 * (Fn.softplus(-lp).mean() + Fn.softplus(ln).mean()))


def make_model(method, ep):
    body = copy.deepcopy(NET0.body)
    gnet = None
    if method.startswith("gbfull") or method.startswith("gbl2sp"):
        body = body.to_plain()
    if method.startswith("gd"):
        from wsreg.models import GDeltaBody
        gh = int(method.split(":")[0][2:] or 30)
        plain = body.to_plain() if hasattr(body, "to_plain") else body
        body = GDeltaBody(plain, gh, 20 if gh >= 30 else gh)
    body.eval()
    with torch.no_grad():
        ag = torch.Generator().manual_seed(ep["seed"] + 7)
        aug = handwriting_aug(ep["pos"].repeat(64, 1, 1), ag)
        fp_ = Fn.normalize(body_feats(body, torch.cat([ep["pos"], aug])), dim=1)
        proto = Fn.normalize(fp_.mean(0), dim=0)
        s_pos = fp_ @ proto
        s_neg = Fn.normalize(body_feats(body, pool_tr_eval), dim=1) @ proto
        b0 = 0.5 * (float(s_pos.mean()) + float(torch.quantile(s_neg, 0.995)))
    return body, Head(proto, b0), gnet


def run_episode(method, ep):
    body, head, gnet = make_model(method, ep)
    lam = 0.0
    if method in ("full", "gbfull") or method.startswith("l2sp:") or method.startswith("gbl2sp:") or method.startswith("lr:"):
        lr_body = float(env("LR_BODY", "1e-4"))
        if method.startswith("lr:"):
            lr_body = float(method.split(":")[1])
        if "l2sp:" in method:
            lam = float(method.split(":")[1])
        body_params = list(body.parameters())
    elif method.startswith("last"):
        k = int(method[4:])
        blocks = [m for m in body if isinstance(m, nn.Sequential)]
        body_params = [p for m in blocks[-k:] for p in m.parameters()]
        lr_body = float(env("LR_BODY", "1e-4"))
    elif method.startswith("gd"):
        body_params = body.gparams()
        lr_body = float(method.split(":")[1])
    elif method == "gb" or method.startswith("gblr:"):
        body_params = body.gparams()
        lr_body = float(method.split(":")[1]) if ":" in method else float(env("GB_LR", "1e-3"))
    else:
        body_params = []
        lr_body = 0.0
    for p in body.parameters():
        p.requires_grad_(False)
    for p in body_params:
        p.requires_grad_(True)
    ref = [p.detach().clone() for p in body_params]
    ref_norm = sum(float((r ** 2).sum()) for r in ref) if ref else 1.0
    groups = [{"params": list(head.parameters()), "lr": LR_HEAD}]
    if body_params:
        groups.append({"params": body_params, "lr": lr_body})
    opt = torch.optim.Adam(groups)
    g = torch.Generator().manual_seed(77 + ep["seed"])
    w0 = [p.detach().clone() for p in body.parameters()]
    w0n = sum(float((q ** 2).sum()) for q in w0)
    cur = {"step": [], "train_auc": [], "val_auc": [], "val_ap": [], "train_bce": [], "val_bce": [], "batch_loss": [], "body_rel_change": []}

    def fwd(imgs):
        return head(body_feats(body, imgs))

    @torch.no_grad()
    def record(t, bl):
        lp_tr, ln_tr = fwd(ep["pos"]), fwd(pool_tr_eval)
        lp_va, ln_va = fwd(ep["test"]), fwd(ep["neg"])
        cur["step"].append(t)
        cur["train_auc"].append(auroc(lp_tr, ln_tr))
        cur["val_auc"].append(auroc(lp_va, ln_va))
        cur["val_ap"].append(avg_prec(lp_va, ln_va))
        cur["train_bce"].append(bce(lp_tr, ln_tr))
        cur["val_bce"].append(bce(lp_va, ln_va))
        cur["batch_loss"].append(bl)
        cur["body_rel_change"].append((sum(float(((p - q) ** 2).sum()) for p, q in zip(body.parameters(), w0)) / w0n) ** 0.5)

    record(0, None)
    with torch.no_grad():
        s0 = {"s_pos": fwd(ep["test"]).tolist(), "s_neg_all": fwd(ep["neg"]).tolist(), "cal_top": fwd(pool_cal).sort(descending=True).values[:100].tolist()}
    for t in range(1, STEPS + 1):
        pos = handwriting_aug(ep["pos"].repeat(NPA // 2, 1, 1), g)
        neg = handwriting_aug(pool_tr[torch.randint(0, len(pool_tr), (NNEG,), generator=g)], g)
        lg = head(body(torch.cat([pos, neg]).unsqueeze(1)))
        loss = 0.5 * (Fn.softplus(-lg[:NPA]).mean() + Fn.softplus(lg[NPA:]).mean())
        tot = loss
        if lam > 0:
            tot = tot + lam * sum(((p - r) ** 2).sum() for p, r in zip(body_params, ref)) / ref_norm
        opt.zero_grad()
        tot.backward()
        opt.step()
        if t % EVAL_EVERY == 0:
            record(t, float(loss.detach()))
    with torch.no_grad():
        s_pos, s_neg, s_cal = fwd(ep["test"]), fwd(ep["neg"]), fwd(pool_cal)
    fin = {"char": ep["char"], "name": ep["name"], "episode": ep["episode"], "s_pos": s_pos.tolist(), "s_neg_all": s_neg.tolist(),
           "cal_top": s_cal.sort(descending=True).values[:100].tolist(), "n_cal": len(s_cal), "step0": s0}
    return cur, fin


res = {"split": split, "ckpt": ckpt, "steps": STEPS, "curves": {}, "final": {}}
for m in methods:
    t0 = time.time()
    curves, finals = [], []
    for ep in eps:
        c_, f_ = run_episode(m, ep)
        curves.append(c_)
        finals.append(f_)
    agg = {k: [[cv[k][i] for cv in curves] for i in range(len(curves[0]["step"]))] for k in curves[0] if k != "step"}
    agg["step"] = curves[0]["step"]
    res["curves"][m] = agg
    res["final"][m] = finals
    n_ = len(eps)
    mean = lambda k, i: sum(agg[k][i]) / n_
    both = [sum(1 for f in finals if min(*pr_at(f, k)) >= 0.75) for k in (3, 5)]
    both0 = [sum(1 for f in finals if min(*pr_at(f["step0"], k)) >= 0.75) for k in (3, 5)]
    print("%-18s eps %d | val AUROC %.4f -> %.4f | AP %.3f -> %.3f | val BCE %.3f -> %.3f | change %.3f | both>=0.75 (cal top-3/5) %d/%d -> %d/%d of %d | %.0fs" % (
        m, n_, mean("val_auc", 0), mean("val_auc", -1), mean("val_ap", 0), mean("val_ap", -1), mean("val_bce", 0), mean("val_bce", -1),
        mean("body_rel_change", -1), both0[0], both0[1], both[0], both[1], n_, time.time() - t0), flush=True)
    json.dump(res, open(out, "w"))
