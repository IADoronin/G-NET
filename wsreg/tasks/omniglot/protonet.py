import sys
import os
import time
import torch
import torch.nn.functional as Fn
from wsreg.data.augmentations import handwriting_aug
from wsreg.data.image_classification import load_data
from wsreg.models import Net
from wsreg.tasks.classifier_training import N_TRAIN_POS

init = sys.argv[1]
out = sys.argv[2]
EPISODES = int(sys.argv[3])
WAY, SHOT, QUERY = 30, 2, 5
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
d = load_data("/home/claude/data/omniglot28.pt")
x, y = d["x_bg"], d["y_bg"]
perm = torch.randperm(964, generator=torch.Generator().manual_seed(1))
ids = torch.cat([perm[:300], perm[340:]])
train_mask = torch.zeros(x.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (y == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
by_class = [x[(y == c) & train_mask] for c in ids.tolist()]
z = torch.load(init)
net = Net(z["arch"], z["ncls"])
net.load_state_dict(z["state"])
body = net.body
scale = torch.nn.Parameter(torch.tensor(10.0))
opt = torch.optim.Adam(list(body.parameters()) + [scale], lr=3e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPISODES)
gen = torch.Generator().manual_seed(5)
t0 = time.time()
run_loss, run_acc = 0.0, 0.0
for ep in range(EPISODES):
    cls = torch.randperm(len(ids), generator=gen)[:WAY]
    sup, qry = [], []
    for c in cls.tolist():
        o = torch.randperm(N_TRAIN_POS, generator=gen)
        sup.append(by_class[c][o[:SHOT]])
        qry.append(by_class[c][o[SHOT:SHOT + QUERY]])
    sup = torch.stack(sup).view(-1, 28, 28)
    qry = torch.stack(qry).view(-1, 28, 28)
    imgs = handwriting_aug(torch.cat([sup, qry]), gen)
    f = Fn.normalize(body(imgs.view(-1, 1, 28, 28)), dim=1)
    fs = f[:WAY * SHOT].view(WAY, SHOT, -1).mean(1)
    fq = f[WAY * SHOT:]
    logits = scale * fq @ Fn.normalize(fs, dim=1).t()
    lab = torch.arange(WAY).repeat_interleave(QUERY)
    loss = Fn.cross_entropy(logits, lab)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    run_loss += float(loss)
    run_acc += float((logits.argmax(1) == lab).float().mean())
    if ep % 200 == 199:
        print("episode %d | loss %.3f | %d-way %d-shot query acc %.3f | scale %.1f | %.0fs" % (ep + 1, run_loss / 200, WAY, SHOT, run_acc / 200, float(scale), time.time() - t0), flush=True)
        run_loss, run_acc = 0.0, 0.0
        torch.save({"state": net.state_dict(), "arch": z["arch"], "ncls": z["ncls"], "episode": ep}, out)
torch.save({"state": net.state_dict(), "arch": z["arch"], "ncls": z["ncls"], "episode": EPISODES}, out)
print("done", flush=True)
