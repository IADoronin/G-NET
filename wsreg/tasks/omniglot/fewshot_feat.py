import sys
import os
import json
import time
import torch
import torch.nn.functional as Fn
from wsreg.data.augmentations import handwriting_aug_s as handwriting_aug
from wsreg.data.image_classification import load_data

sys.argv += [""] * 6
ckpt = sys.argv[1]
split = sys.argv[2] or "val"
method = sys.argv[3] or "logreg"
N_AUG = int(sys.argv[4] or 64)
out = sys.argv[5] or "/tmp/fsf.json"
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
from wsreg.models import Net
NETS = []
for path in ckpt.split(","):
    z = torch.load(path)
    n_ = Net(z["arch"], z["ncls"], z.get("size", 28))
    n_.load_state_dict(z["state"])
    n_.eval()
    NETS.append(n_)

d = load_data(os.environ.get("DATA", "/home/claude/data/omniglot28.pt"))
x, y, names = d["x_ev"], d["y_ev"], d["names_ev"]
perm_ev = torch.randperm(659, generator=torch.Generator().manual_seed(2))
pool_ids = perm_ev[350:]
unseen = perm_ev[40:350]
chars = perm_ev[0:40].tolist() if split == "test" else perm_ev[40:60].tolist()


@torch.no_grad()
def feats(imgs):
    out_ = []
    for i in range(0, len(imgs), 1000):
        b = imgs[i:i + 1000].reshape(-1, 1, imgs.shape[-1], imgs.shape[-1])
        out_.append(torch.cat([Fn.normalize(n_.body(b), dim=1) for n_ in NETS], 1))
    return Fn.normalize(torch.cat(out_), dim=1)


TTA = int(os.environ.get("TTA", "0"))
if TTA:
    tg = torch.Generator().manual_seed(21)
    acc_f = feats(x)
    for _ in range(TTA):
        acc_f = acc_f + torch.cat([feats(handwriting_aug(x[i:i + 1000], tg)) for i in range(0, len(x), 1000)])
    FEAT_ALL = Fn.normalize(acc_f, dim=1)
    print("TTA features ready", TTA, flush=True)
else:
    FEAT_ALL = feats(x)
idx_all = torch.arange(len(x))
pool_x = x[torch.isin(y, pool_ids)]
gp = torch.Generator().manual_seed(11)
pp = torch.randperm(len(pool_x), generator=gp)
pool_idx = idx_all[torch.isin(y, pool_ids)]
pool_tr = FEAT_ALL[pool_idx[pp[: len(pp) // 2]]]
PP_ = Fn.normalize(torch.stack([FEAT_ALL[idx_all[y == c]].mean(0) for c in pool_ids.tolist()]), dim=1)
KNN = int(os.environ.get("KNN", "10"))


def hub(f):
    return (f @ PP_.t()).topk(KNN, dim=1).values.mean(1)
pool_cal = FEAT_ALL[pool_idx[pp[len(pp) // 2:]]]
t0 = time.time()
rows = []
for c in chars:
    for e in range(2):
        seed = 100000 + c * 100 + e
        egen = torch.Generator().manual_seed(seed)
        ic = idx_all[y == c]
        xc = x[ic]
        order = torch.randperm(xc.shape[0], generator=egen)
        ineg = idx_all[torch.isin(y, unseen) & (y != c)]
        ineg = ineg[torch.randperm(ineg.shape[0], generator=egen)[:1000]]
        pos = xc[order[:2]]
        test_pos = FEAT_ALL[ic[order[2:]]]
        test_neg = FEAT_ALL[ineg]
        ag = torch.Generator().manual_seed(seed + 7)
        aug = handwriting_aug(pos.repeat(N_AUG, 1, 1), ag)
        fp_ = torch.cat([feats(pos), feats(aug)])
        if method in ("proto", "csls"):
            proto = Fn.normalize(fp_.mean(0, keepdim=True), dim=1)
            if method == "proto":
                def score(f):
                    return (f @ proto.t()).squeeze(1)
            else:
                def score(f):
                    return 2 * (f @ proto.t()).squeeze(1) - hub(f)
            fa, fb = feats(pos[0:1]), feats(pos[1:2])
            augs = fp_[2:].view(N_AUG, 2, -1)
            pa = Fn.normalize(torch.cat([fa, augs[:, 0]]).mean(0, keepdim=True), dim=1)
            pb = Fn.normalize(torch.cat([fb, augs[:, 1]]).mean(0, keepdim=True), dim=1)
            fbb, faa = torch.cat([fb, augs[:, 1]]), torch.cat([fa, augs[:, 0]])
            loo = torch.cat([(fbb @ pa.t()).squeeze(1), (faa @ pb.t()).squeeze(1)])
            if method == "csls":
                loo = torch.cat([2 * (fbb @ pa.t()).squeeze(1) - hub(fbb), 2 * (faa @ pb.t()).squeeze(1) - hub(faa)])
        else:
            w = torch.zeros(fp_.shape[1], requires_grad=True)
            b = torch.zeros(1, requires_grad=True)
            opt = torch.optim.Adam([w, b], lr=0.05)
            for _ in range(200):
                lp = fp_ @ w + b
                ln = pool_tr @ w + b
                loss = Fn.softplus(-lp).mean() + Fn.softplus(ln).mean() + 1e-3 * (w ** 2).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            w, b = w.detach(), b.detach()

            def score(f):
                return f @ w + b
        if os.environ.get("TRANS"):
            M = int(os.environ.get("TRANS"))
            for _ in range(2):
                pile = torch.cat([test_pos, test_neg])
                sc = score(pile)
                thr0 = float(score(pool_cal).topk(3).values[-1])
                top = sc.topk(M).indices
                top = top[sc[top] > thr0]
                if len(top) == 0:
                    break
                wsum = torch.cat([fp_[:2] * 4, pile[top]])
                proto = Fn.normalize(Fn.normalize(fp_.mean(0, keepdim=True), dim=1) * 2 + pile[top].mean(0, keepdim=True) * min(len(top), M) / M, dim=1)
        s_cal = score(pool_cal)
        s_pos = score(test_pos)
        s_neg = score(test_neg)
        allv = torch.cat([s_pos, s_neg])
        lab = torch.cat([torch.ones(len(s_pos)), torch.zeros(len(s_neg))])
        r = allv.argsort().argsort().float() + 1
        au = float((r[: len(s_pos)].sum() - len(s_pos) * (len(s_pos) + 1) / 2) / (len(s_pos) * len(s_neg)))
        o = allv.argsort(descending=True)
        l = lab[o]
        ap = float(((l.cumsum(0) / torch.arange(1, len(l) + 1)) * l).sum() / l.sum())
        rec = {"char": c, "name": str(names[c]), "episode": e + 1, "auroc": au, "ap": ap, "s_pos": s_pos.tolist(), "s_neg_sorted_top": s_neg.sort(descending=True).values[:50].tolist(),
               "cal_quantiles": {str(q): float(torch.quantile(s_cal, q)) for q in [0.99, 0.995, 0.997, 0.998, 0.999]},
               "cal_top": s_cal.sort(descending=True).values[:100].tolist(), "n_cal": len(s_cal), "s_neg_all": s_neg.tolist()}
        if method in ("proto", "csls"):
            cand = torch.linspace(float(s_cal.quantile(0.98)), float(s_cal.max()), 200)
            best = {}
            for delta in [0.0, 0.01, 0.02, 0.03, 0.04]:
                bt, bm = None, -1
                for t in cand:
                    R = float((loo + delta >= t).float().mean())
                    FP = 1000 * float((s_cal >= t).float().mean())
                    P = 18 * R / (18 * R + FP) if R > 0 else 0
                    if min(P, R) > bm:
                        bm, bt = min(P, R), float(t)
                best[str(delta)] = bt
            rec["loo_thr"] = best
            rec["loo"] = loo.tolist()
        rows.append(rec)
json.dump(rows, open(out, "w"))
res = {}
for q in ["0.99", "0.995", "0.997", "0.998", "0.999"]:
    ps, rs, both = [], [], 0
    for rr in rows:
        t = rr["cal_quantiles"][q]
        tp = sum(1 for v in rr["s_pos"] if v > t)
        fp = sum(1 for v in rr["s_neg_sorted_top"] if v > t)
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        rcl = tp / len(rr["s_pos"])
        ps.append(p)
        rs.append(rcl)
        both += (p >= 0.75 and rcl >= 0.75)
    res[q] = (sum(ps) / len(ps), sum(rs) / len(rs), both)
if method in ("proto", "csls"):
    for delta in ["0.0", "0.01", "0.02", "0.03", "0.04"]:
        ps, rs, both = [], [], 0
        for rr in rows:
            t = rr["loo_thr"][delta]
            tp = sum(1 for v in rr["s_pos"] if v >= t)
            fp = sum(1 for v in rr["s_neg_sorted_top"] if v >= t)
            p = tp / (tp + fp) if tp + fp > 0 else 0.0
            rcl = tp / len(rr["s_pos"])
            ps.append(p); rs.append(rcl); both += (p >= 0.75 and rcl >= 0.75)
        res["loo+" + delta] = (sum(ps) / len(ps), sum(rs) / len(rs), both)
print("%s %s %s | AUROC %.4f | AP %.3f | %.0fs" % (ckpt, split, method, sum(r["auroc"] for r in rows) / len(rows), sum(r["ap"] for r in rows) / len(rows), time.time() - t0))
for q, (p, rcl, both) in res.items():
    print("  threshold %s: mean precision %.3f recall %.3f | episodes with both >= 0.75: %d of %d" % (q, p, rcl, both, len(rows)))
