import sys
import os
import json
import torch
import torch.nn.functional as Fn
from wsreg.data.augmentations import handwriting_aug_s as handwriting_aug
from wsreg.data.image_classification import load_data
from wsreg.models import Net
from wsreg.tasks.classifier_training import N_TRAIN_POS

paths = sys.argv[1].split(",")
TTA = int(sys.argv[2])
out = sys.argv[3]
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
d = load_data(os.environ.get("DATA", "/home/claude/data/omniglot28.pt"))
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
xte, yte = x[sel_te], remap[y[sel_te]]
nets = []
for p in paths:
    z = torch.load(p)
    n = Net(z["arch"], z["ncls"], z.get("size", 28))
    n.load_state_dict(z["state"])
    n.eval()
    nets.append(n)


@torch.no_grad()
def probs(imgs):
    return sum(torch.cat([torch.softmax(n(imgs[i:i + 400]), 1) for i in range(0, len(imgs), 400)]) for n in nets) / len(nets)


with torch.no_grad():
    P = probs(xte)
    g = torch.Generator().manual_seed(31)
    for _ in range(TTA):
        P = P + probs(handwriting_aug(xte, g))
pred = P.argmax(1)
rows = []
for c in range(300):
    m = yte == c
    k = pred == c
    tp = int((k & m).sum())
    prec = tp / int(k.sum()) if k.any() else float("nan")
    rec = tp / int(m.sum())
    alpha, ch = str(names[int(ids[c])]).split("/")
    wrong = [str(names[int(ids[int(v)])]) for v in pred[m & ~k].tolist()]
    stolen = [str(names[int(ids[int(v)])]) for v in yte[k & ~m].tolist()]
    rows.append({"alphabet": alpha, "character": ch, "n_test": int(m.sum()), "tp": tp, "precision": prec, "recall": rec, "confused_as": wrong, "false_from": stolen})
both = sum(1 for r in rows if r["recall"] >= 0.75 and r["precision"] == r["precision"] and r["precision"] >= 0.75)
acc = float((pred == yte).float().mean())
json.dump({"paths": paths, "tta": TTA, "acc": acc, "both": both, "rows": rows}, open(out, "w"), ensure_ascii=False)
print("%s TTA %d | acc %.3f | recall>=0.75 %d | precision>=0.75 %d | both %d of 300" % (sys.argv[1], TTA, acc, sum(r["recall"] >= 0.75 for r in rows),
      sum(1 for r in rows if r["precision"] == r["precision"] and r["precision"] >= 0.75), both))
