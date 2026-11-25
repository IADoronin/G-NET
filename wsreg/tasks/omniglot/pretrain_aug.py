import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from wsreg.data.augmentations import handwriting_aug
from wsreg.data.image_classification import load_data, random_shift
from wsreg.models.weight_mlp import D_IN
from wsreg.tasks.classifier_training import N_TRAIN_POS

h1, h2 = int(sys.argv[1]), int(sys.argv[2])
use_aug = int(sys.argv[3])
epochs = int(sys.argv[4])
out = sys.argv[5]
torch.manual_seed(0)
d = load_data("/home/claude/data/omniglot28.pt")
x, y = d["x_bg"], d["y_bg"]
perm = torch.randperm(964, generator=torch.Generator().manual_seed(1))
ids = perm[:300]
train_mask = torch.zeros(x.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (y == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
remap = torch.full((964,), -1, dtype=torch.long)
remap[ids] = torch.arange(300)
sel = train_mask & torch.isin(y, ids)
xt, yt = x[sel], remap[y[sel]]
sel_te = (~train_mask) & torch.isin(y, ids)
xte, yte = x[sel_te].reshape(-1, D_IN), remap[y[sel_te]]
net = nn.Sequential(nn.Linear(D_IN, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 300))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
gen = torch.Generator().manual_seed(3)
t0 = time.time()


def report(ep):
    with torch.no_grad():
        pred = net(xte).argmax(1)
    rec = torch.stack([(pred[yte == c] == c).float().mean() for c in range(300)])
    print("epoch %d | val acc %.3f | symbols with recall >= 0.75: %d of 300 | recall 0: %d | %.0fs" % (ep, (pred == yte).float().mean(), int((rec >= 0.75).sum()), int((rec == 0).sum()), time.time() - t0), flush=True)


for ep in range(epochs):
    order = torch.randperm(xt.shape[0], generator=gen)
    for i in range(0, len(order), 128):
        idx = order[i:i + 128]
        xb = handwriting_aug(xt[idx], gen) if use_aug else random_shift(xt[idx], gen)
        loss = Fn.cross_entropy(net(xb.reshape(-1, D_IN)), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    sched.step()
    if ep % 20 == 19 or ep == epochs - 1:
        report(ep + 1)
torch.save(net.state_dict(), out)
