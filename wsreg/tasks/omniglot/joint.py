import sys
import time
import torch
import torch.nn.functional as Fn
from wsreg.data.image_classification import load_data, random_shift
from wsreg.models.weight_mlp import D_IN, N_PARAMS, forward, init_params
from wsreg.regularizers.fnet import InvariantF, count_params, supcon_loss
from wsreg.tasks.classifier_training import N_TRAIN_POS, auroc

data_path = sys.argv[1]
lam = float(sys.argv[2])
out_prefix = sys.argv[3]
n_tasks = int(sys.argv[4]) if len(sys.argv) > 4 else 300
S = int(sys.argv[5]) if len(sys.argv) > 5 else 8
STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else 200
WARMUP = 40
N_NEG = 128
CHUNK = 50

torch.manual_seed(0)
d = load_data(data_path)
x, y = d["x_bg"], d["y_bg"]
perm = torch.randperm(964, generator=torch.Generator().manual_seed(1))
task_ids = perm[:n_tasks].tolist()
train_mask = torch.zeros(x.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (y == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
pool_mask = train_mask & torch.isin(y, perm[:300].clone())
pool_x, pool_y = x[pool_mask], y[pool_mask]
x_pos = torch.stack([x[(y == c) & train_mask] for c in task_ids])
x_pos_test = torch.stack([x[(y == c) & ~train_mask] for c in task_ids])
neg_test = x[~train_mask & torch.isin(y, perm[:300].clone())]
neg_test = neg_test[torch.randperm(neg_test.shape[0], generator=torch.Generator().manual_seed(9))[:500]]

gen = torch.Generator().manual_seed(1000)
P = torch.cat([init_params(S, torch.Generator().manual_seed(1000 + c)) for c in task_ids]).view(n_tasks, S, N_PARAMS)
P.requires_grad_(True)
opt_f = torch.optim.Adam([P], lr=3e-3)
model = InvariantF()
opt_F = torch.optim.Adam(model.parameters(), lr=1e-3)
tid = torch.arange(n_tasks).repeat_interleave(S)
print("tasks %d seeds %d steps %d lambda %.3g | F params %d" % (n_tasks, S, STEPS, lam, count_params(model)), flush=True)


def task_batches():
    xb = []
    for t in range(n_tasks):
        idx = torch.randint(0, pool_x.shape[0], (N_NEG,), generator=gen)
        idx = idx[pool_y[idx] != task_ids[t]]
        while idx.shape[0] < N_NEG:
            extra = torch.randint(0, pool_x.shape[0], (N_NEG,), generator=gen)
            idx = torch.cat([idx, extra[pool_y[extra] != task_ids[t]]])[:N_NEG]
        xb.append(torch.cat([x_pos[t], pool_x[idx]], 0))
    xb = random_shift(torch.stack(xb).view(-1, 28, 28), gen).view(n_tasks, N_TRAIN_POS + N_NEG, D_IN)
    yb = torch.cat([torch.ones(N_TRAIN_POS), torch.zeros(N_NEG)])
    w = torch.where(yb > 0.5, torch.full_like(yb, N_NEG / N_TRAIN_POS), torch.ones_like(yb))
    return xb, yb, w


@torch.no_grad()
def eval_auc(sample=60):
    ts = torch.randperm(n_tasks, generator=torch.Generator().manual_seed(5))[:sample]
    aucs = []
    for t in ts:
        xb = torch.cat([x_pos_test[t], neg_test], 0).view(-1, D_IN)
        yb = torch.cat([torch.ones(x_pos_test.shape[1]), torch.zeros(neg_test.shape[0])])
        lg = forward(P[t], xb)
        aucs += [auroc(lg[s], yb) for s in range(S)]
    return sum(aucs) / len(aucs)


import os
ckpt_path = out_prefix + "_ckpt.pt"
start = 0
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path)
    with torch.no_grad():
        P.copy_(ck["P"])
    opt_f.load_state_dict(ck["opt_f"])
    model.load_state_dict(ck["model"])
    opt_F.load_state_dict(ck["opt_F"])
    gen.set_state(ck["gen"])
    start = ck["step"] + 1
    print("resumed from step", start, flush=True)
t0 = time.time()
for step in range(start, STEPS):
    xb, yb, w = task_batches()
    opt_f.zero_grad()
    opt_F.zero_grad()
    bce_total = 0.0
    for a in range(0, n_tasks, CHUNK):
        Pc = P[a:a + CHUNK]
        logits = forward(Pc, xb[a:a + CHUNK].unsqueeze(1))
        l = Fn.binary_cross_entropy_with_logits(logits, yb.expand_as(logits), reduction="none")
        l = (l * w).sum(-1) / w.sum()
        l.sum().backward()
        bce_total += float(l.detach().mean())
    z = model(P.view(-1, N_PARAMS))
    sc = supcon_loss(z, tid)
    lam_t = lam if step >= WARMUP else 0.0
    Pgrad_bce = P.grad.clone()
    P.grad = None
    sc.backward()
    P.grad = Pgrad_bce + lam_t * P.grad
    opt_f.step()
    opt_F.step()
    if step % 20 == 19:
        torch.save({"P": P.detach(), "opt_f": opt_f.state_dict(), "model": model.state_dict(), "opt_F": opt_F.state_dict(), "gen": gen.get_state(), "step": step}, ckpt_path)
    if step % 10 == 0 or step == STEPS - 1:
        msg = "step %d bce %.4f supcon %.3f t %.0fs" % (step, bce_total / (n_tasks / CHUNK), sc.item(), time.time() - t0)
        if step % 40 == 0 or step == STEPS - 1:
            msg += " auc %.4f" % eval_auc()
        print(msg, flush=True)

with torch.no_grad():
    Pf = P.detach().view(-1, N_PARAMS)
    aucs = []
    for t in range(n_tasks):
        xb = torch.cat([x_pos_test[t], neg_test], 0).view(-1, D_IN)
        yb = torch.cat([torch.ones(x_pos_test.shape[1]), torch.zeros(neg_test.shape[0])])
        lg = forward(P[t], xb)
        aucs += [auroc(lg[s], yb) for s in range(S)]
    Z = torch.cat([model(Pf[i:i + 512]) for i in range(0, Pf.shape[0], 512)])
task_t = torch.tensor(task_ids).repeat_interleave(S)
torch.save({"P": Pf, "task": task_t, "auc": torch.tensor(aucs), "task_ids": task_ids, "split": "bg"}, out_prefix + "_zoo.pt")
torch.save({"state": model.state_dict(), "kind": "inv", "h": 16, "emb": 32, "mu": Pf.mean(0), "sd": Pf.std(0) + 1e-6, "Z_train": Z, "tid_train": tid, "lam": lam}, out_prefix + "_F.pt")
Zn = Fn.normalize(Z, dim=1)
sim = Zn @ Zn.t()
sim.fill_diagonal_(-2)
print("final mean auc %.4f | own-zoo LOO retrieval %.3f | %.0fs" % (sum(aucs) / len(aucs), float((tid[sim.argmax(1)] == tid).float().mean()), time.time() - t0), flush=True)
