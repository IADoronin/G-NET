import sys
import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from wsreg.data.augmentations import handwriting_aug_s as handwriting_aug
from wsreg.data.image_classification import load_data, random_shift
from wsreg.models import Net
from wsreg.models.weight_mlp import D_IN
from wsreg.tasks.classifier_training import N_TRAIN_POS

arch = sys.argv[1]
use_aug = int(sys.argv[2])
epochs = int(sys.argv[3])
out = sys.argv[4]
NCLS = int(sys.argv[5]) if len(sys.argv) > 5 else 300
ALLIMG = int(__import__("os").environ.get("ALLIMG", "0"))
torch.manual_seed(0)
torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "1")))
d = load_data(__import__("os").environ.get("DATA", "/home/claude/data/omniglot28.pt"))
x, y = d["x_bg"], d["y_bg"]
perm = torch.randperm(964, generator=torch.Generator().manual_seed(1))
ids = perm[:300] if NCLS == 300 else (torch.arange(964) if NCLS == 964 else torch.cat([perm[:300], perm[340:]]))
train_mask = torch.zeros(x.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (y == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
remap = torch.full((964,), -1, dtype=torch.long)
remap[ids] = torch.arange(len(ids))
sel = (train_mask | bool(ALLIMG)) & torch.isin(y, ids)
xt, yt = x[sel], remap[y[sel]]
sel_te = (~train_mask) & torch.isin(y, ids)
xte, yte = x[sel_te], remap[y[sel_te]]
NC = len(ids)




SIZE = x.shape[-1]
net = Net(arch, NC, SIZE)
n_body = sum(p.numel() for p in net.body.parameters())
print("arch %s | body params %d | classes %d | aug %d | epochs %d" % (arch, n_body, NC, use_aug, epochs), flush=True)
opt = torch.optim.Adam(net.parameters(), lr=float(__import__("os").environ.get("LR", "1e-3")))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
gen = torch.Generator().manual_seed(3)
t0 = time.time()
xe_, ye_ = d["x_ev"], d["y_ev"]
perm_ev = torch.randperm(659, generator=torch.Generator().manual_seed(2))
unseen = perm_ev[40:350]
u_idx = torch.isin(ye_, unseen).nonzero().squeeze(1)
EPS = []
for c in perm_ev[40:60].tolist():
    for e in range(2):
        egen = torch.Generator().manual_seed(100000 + c * 100 + e)
        ic = (ye_ == c).nonzero().squeeze(1)
        order = torch.randperm(len(ic), generator=egen)
        ineg = u_idx[ye_[u_idx] != c]
        ineg = ineg[torch.randperm(len(ineg), generator=egen)[:1000]]
        EPS.append((ic[order[:2]], ic[order[2:]], ineg))
pos_map = torch.full((len(xe_),), -1, dtype=torch.long)
pos_map[u_idx] = torch.arange(len(u_idx))


def fs_auroc():
    net.eval()
    with torch.no_grad():
        F_ = Fn.normalize(torch.cat([net.body(xe_[u_idx[i:i + 500]].unsqueeze(1)) for i in range(0, len(u_idx), 500)]), dim=1)
    net.train()
    out_ = []
    for sp, tp, tn in EPS:
        pr = Fn.normalize(F_[pos_map[sp]].mean(0), dim=0)
        s_p, s_n = F_[pos_map[tp]] @ pr, F_[pos_map[tn]] @ pr
        out_.append(float((s_p.unsqueeze(1) > s_n.unsqueeze(0)).float().mean()))
    return sum(out_) / len(out_)


CURVE = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "fs_epoch": [], "fs_val_auroc": []}


def evaluate():
    net.eval()
    with torch.no_grad():
        lg_ = torch.cat([net(xte[i:i + 500]) for i in range(0, len(xte), 500)])
        pred = lg_.argmax(1)
        evaluate.loss = float(Fn.cross_entropy(lg_, yte)) if len(yte) else float("nan")
    net.train()
    rec = torch.zeros(NC)
    prec = torch.full((NC,), float("nan"))
    for c in range(NC):
        rec[c] = (pred[yte == c] == c).float().mean()
        k = pred == c
        if k.any():
            prec[c] = (yte[k] == c).float().mean()
    both = ((rec >= 0.75) & (prec >= 0.75)).sum()
    return float((pred == yte).float().mean()), rec, prec, int(both)


for ep in range(epochs):
    order = torch.randperm(xt.shape[0], generator=gen)
    tl_, nb_ = 0.0, 0
    for i in range(0, len(order), 128):
        idx = order[i:i + 128]
        xb = handwriting_aug(xt[idx], gen) if use_aug else random_shift(xt[idx], gen)
        loss = Fn.cross_entropy(net(xb), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        tl_ += float(loss.detach())
        nb_ += 1
    sched.step()
    if len(yte):
        acc_e, _, _, _ = evaluate()
        CURVE["epoch"].append(ep + 1)
        CURVE["train_loss"].append(tl_ / nb_)
        CURVE["val_loss"].append(evaluate.loss)
        CURVE["val_acc"].append(acc_e)
    if ep % 5 == 4 or ep == 0:
        CURVE["fs_epoch"].append(ep + 1)
        CURVE["fs_val_auroc"].append(fs_auroc())
        print("epoch %d | train loss %.3f | val loss %.3f | new-symbol val AUROC %.4f | %.0fs" % (ep + 1, tl_ / nb_, CURVE["val_loss"][-1] if CURVE["val_loss"] else float("nan"), CURVE["fs_val_auroc"][-1], time.time() - t0), flush=True)
        json.dump(CURVE, open(out.replace(".pt", "_curve.json"), "w"))
    if ep % 10 == 9 or ep == epochs - 1:
        acc, rec, prec, both = evaluate()
        print("epoch %d | val acc %.3f | recall>=0.75: %d | precision>=0.75: %d | both: %d of %d | min recall %.2f | %.0fs" % (
            ep + 1, acc, int((rec >= 0.75).sum()), int((prec >= 0.75).sum()), both, NC, float(rec.min()), time.time() - t0), flush=True)
torch.save({"state": net.state_dict(), "arch": arch, "ncls": NC, "ids": ids, "size": SIZE}, out)
acc, rec, prec, both = evaluate()
json.dump({"curve": CURVE, "arch": arch, "acc": acc, "recall": rec.tolist(), "precision": [None if v != v else float(v) for v in prec.tolist()], "both": both}, open(out.replace(".pt", ".json"), "w"))
print("done", flush=True)
