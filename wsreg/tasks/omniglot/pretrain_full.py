import sys
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from wsreg.data.image_classification import load_data, random_shift
from wsreg.models.weight_mlp import D_IN, H1, H2
from wsreg.tasks.classifier_training import N_TRAIN_POS

data_path = sys.argv[1]
out = sys.argv[2]
torch.manual_seed(0)
d = load_data(data_path)
x, y = d["x_bg"], d["y_bg"]
perm = torch.randperm(964, generator=torch.Generator().manual_seed(1))
ids = perm[:300]
train_mask = torch.zeros(x.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (y == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
sel = train_mask & torch.isin(y, ids)
xt, yt = x[sel], y[sel]
remap = torch.full((964,), -1, dtype=torch.long)
remap[ids] = torch.arange(300)
yt = remap[yt]
sel_te = (~train_mask) & torch.isin(y, ids)
xte, yte = x[sel_te], remap[y[sel_te]]

net = nn.Sequential(nn.Linear(D_IN, H1), nn.ReLU(), nn.Linear(H1, H2), nn.ReLU(), nn.Linear(H2, 300))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
gen = torch.Generator().manual_seed(3)
for epoch in range(60):
    order = torch.randperm(xt.shape[0], generator=gen)
    for i in range(0, len(order), 128):
        idx = order[i:i + 128]
        xb = random_shift(xt[idx], gen).reshape(-1, D_IN)
        loss = Fn.cross_entropy(net(xb), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    if epoch % 10 == 9:
        with torch.no_grad():
            acc = (net(xte.reshape(-1, D_IN)).argmax(1) == yte).float().mean()
        print(epoch, "loss %.3f test acc %.3f" % (loss.item(), acc), flush=True)

W1, b1 = net[0].weight.detach(), net[0].bias.detach()
W2, b2 = net[2].weight.detach(), net[2].bias.detach()
torch.save({"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": net[4].weight.detach(), "b3": net[4].bias.detach()}, out)
