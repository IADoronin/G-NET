import json
import torch
import torch.nn.functional as Fn
from wsreg.data.image_classification import load_data
from wsreg.models.weight_mlp import D_IN
from wsreg.tasks.classifier_training import N_TRAIN_POS

d = load_data("/home/claude/data/omniglot28.pt")
x, y, names = d["x_bg"], d["y_bg"], d["names_bg"]
perm = torch.randperm(964, generator=torch.Generator().manual_seed(1))
ids = perm[:300]
train_mask = torch.zeros(x.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (y == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
remap = torch.full((964,), -1, dtype=torch.long)
remap[ids] = torch.arange(300)
sel_te = (~train_mask) & torch.isin(y, ids)
xte, yte = x[sel_te].reshape(-1, D_IN), remap[y[sel_te]]
sel_tr = train_mask & torch.isin(y, ids)
xtr, ytr = x[sel_tr].reshape(-1, D_IN), remap[y[sel_tr]]


def run(W1, b1, W2, b2, W3, b3, z):
    return Fn.relu(Fn.relu(z @ W1.t() + b1) @ W2.t() + b2) @ W3.t() + b3


bb = torch.load("runs/backbone_full.pt")
ck = torch.load("runs/gbo_sin_h30_ckpt.pt")
gbody = torch.load("runs/gbo_sin_h30_body.pt")
nets = {
    "бэкбон (несжатый)": (bb["W1"], bb["b1"], bb["W2"], bb["b2"], bb["W3"], bb["b3"]),
    "тело из G 21×": (gbody["W1"], gbody["b1"], gbody["W2"], gbody["b2"], ck["net"]["4.weight"], ck["net"]["4.bias"]),
}
rows = []
summary = {}
for name, P in nets.items():
    with torch.no_grad():
        lg = run(*P, xte)
        lt = run(*P, xtr)
    pred = lg.argmax(1)
    prob = torch.softmax(lg, 1)
    r = prob.argsort(0).argsort(0).float() + 1
    acc_tr = float((lt.argmax(1) == ytr).float().mean())
    per = []
    for c in range(300):
        tp = int(((pred == c) & (yte == c)).sum())
        fp = int(((pred == c) & (yte != c)).sum())
        fn = int(((pred != c) & (yte == c)).sum())
        prec = tp / (tp + fp) if tp + fp > 0 else float("nan")
        rec = tp / (tp + fn)
        m = yte == c
        npos = float(m.sum())
        au = (float(r[m, c].sum()) - npos * (npos + 1) / 2) / (npos * (len(yte) - npos))
        alpha, ch = str(names[int(ids[c])]).split("/")
        per.append({"model": name, "class": c, "alphabet": alpha, "character": ch, "n_test": int(npos), "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "auroc": au})
    rows += per
    precs = [q["precision"] for q in per if q["precision"] == q["precision"]]
    summary[name] = {"accuracy": float((pred == yte).float().mean()), "train_accuracy": acc_tr, "macro_precision": sum(precs) / len(precs), "n_never_predicted": 300 - len(precs),
                     "macro_recall": sum(q["recall"] for q in per) / 300, "macro_auroc": sum(q["auroc"] for q in per) / 300,
                     "recall_hist": {str(v): sum(1 for q in per if abs(q["recall"] - v) < 1e-9) for v in [0, 0.25, 0.5, 0.75, 1.0]}}
json.dump({"rows": rows, "summary": summary}, open("runs/old_symbols.json", "w"), ensure_ascii=False)
print(json.dumps(summary, ensure_ascii=False, indent=1))
print(rows[0], rows[300])
