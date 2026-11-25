import sys
import json
import torch
from wsreg.data.image_classification import load_data
from wsreg.models.weight_mlp import D_IN, forward

NPOS = 2
d = load_data("/home/claude/data/omniglot28.pt")
perm_ev = torch.randperm(659, generator=torch.Generator().manual_seed(2))
x, y, names = d["x_ev"], d["y_ev"], d["names_ev"]
unseen = perm_ev[40:350]
eps = []
for c in perm_ev[0:40].tolist():
    for e in range(2):
        seed = 100000 + c * 100 + e
        egen = torch.Generator().manual_seed(seed)
        xc = x[y == c]
        order = torch.randperm(xc.shape[0], generator=egen)
        xneg_all = x[torch.isin(y, unseen) & (y != c)]
        x_neg = xneg_all[torch.randperm(xneg_all.shape[0], generator=egen)[:1000]]
        eps.append({"c": c, "e": e, "test": xc[order[NPOS:]].reshape(-1, D_IN), "neg": x_neg.reshape(-1, D_IN)})


def ap(scores, labels):
    o = scores.argsort(descending=True)
    l = labels[o]
    tp = l.cumsum(0)
    prec = tp / torch.arange(1, len(l) + 1)
    return float((prec * l).sum() / l.sum())


def auroc(scores, labels):
    r = scores.argsort().argsort().float() + 1
    npos = labels.sum()
    return float((r[labels > 0.5].sum() - npos * (npos + 1) / 2) / (npos * (len(labels) - npos)))


methods = sys.argv[1].split(",")
labels = sys.argv[2].split("|")
rows = []
for m, lab in zip(methods, labels):
    P = torch.load("runs/c4_save_n2_P_%s.pt" % m.replace("/", "_").replace(":", "_")).float()
    for i, ep in enumerate(eps):
        with torch.no_grad():
            lp = forward(P[i], ep["test"]).mean(0)
            ln = forward(P[i], ep["neg"]).mean(0)
        s = torch.cat([lp, ln])
        yl = torch.cat([torch.ones(len(lp)), torch.zeros(len(ln))])
        tp = int((lp > 0).sum())
        fp = int((ln > 0).sum())
        k = len(lp)
        top = s.argsort(descending=True)[:k]
        p_at_k = float(yl[top].mean())
        alpha, ch = str(names[ep["c"]]).split("/")
        rows.append({"model": lab, "alphabet": alpha, "character": ch, "episode": ep["e"] + 1, "n_pos": k, "n_neg": len(ln), "tp": tp, "fp": fp,
                     "precision": tp / (tp + fp) if tp + fp > 0 else float("nan"), "recall": tp / k, "precision_at_18": p_at_k, "auroc": auroc(s, yl), "ap": ap(s, yl)})
json.dump(rows, open("runs/new_symbols.json", "w"), ensure_ascii=False)
for lab in labels:
    r = [q for q in rows if q["model"] == lab]
    pr = [q["precision"] for q in r if q["precision"] == q["precision"]]
    print("%-40s precision@0 %.3f recall@0 %.3f | precision among top-18 %.3f | AUROC %.4f | AP %.3f | mean FP %.1f of 1000" % (
        lab, sum(pr) / len(pr), sum(q["recall"] for q in r) / len(r), sum(q["precision_at_18"] for q in r) / len(r), sum(q["auroc"] for q in r) / len(r), sum(q["ap"] for q in r) / len(r), sum(q["fp"] for q in r) / len(r)))
