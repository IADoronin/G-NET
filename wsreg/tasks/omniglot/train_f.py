import sys
import time
import torch
from wsreg.regularizers.fnet import InvariantF, PlainF, count_params, permute_and_scale, supcon_loss

zoo_path = sys.argv[1]
kind = sys.argv[2]
steps = int(sys.argv[3])
out = sys.argv[4]
H = int(sys.argv[5]) if len(sys.argv) > 5 else 16
EMB = int(sys.argv[6]) if len(sys.argv) > 6 else 32
n_hold = 8

torch.manual_seed(0)
z = torch.load(zoo_path)
P, task = z["P"], z["task"]
task_ids = z["task_ids"]
n_seeds = int((task == task_ids[0]).sum())
tid = torch.tensor([task_ids.index(int(t)) for t in task])
within = torch.arange(P.shape[0]) % n_seeds
train_mask = within < n_seeds - n_hold

mu = P[train_mask].mean(0)
sd = P[train_mask].std(0) + 1e-6

model = InvariantF(h=H, emb=EMB) if kind == "inv" else PlainF()
print(kind, "params", count_params(model), flush=True)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
gen = torch.Generator().manual_seed(1)
n_tasks = len(task_ids)
tr_idx = train_mask.nonzero().squeeze(1)


def embed(m, p):
    if kind == "plain":
        return m((p - mu) / sd)
    return m(p)


def batch_indices():
    ts = torch.randperm(n_tasks, generator=gen)[:32]
    sel = []
    for t in ts:
        cand = tr_idx[tid[tr_idx] == t]
        sel.append(cand[torch.randperm(len(cand), generator=gen)[:4]])
    return torch.cat(sel)


t0 = time.time()
for step in range(steps):
    idx = batch_indices()
    p = P[idx]
    if kind == "plain":
        p = permute_and_scale(p, gen)
    p = p + torch.randn_like(p) * 0.01 * P.std()
    zb = embed(model, p)
    loss = supcon_loss(zb, tid[idx])
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 200 == 0:
        print(step, "loss %.3f" % loss.item(), "t %.0fs" % (time.time() - t0), flush=True)

model.eval()
with torch.no_grad():
    Z = torch.cat([embed(model, P[i:i + 512]) for i in range(0, P.shape[0], 512)])


def retrieval(zq, tq, zg, tg, exclude_self=False):
    sim = zq @ zg.t()
    if exclude_self:
        sim.fill_diagonal_(-2)
    nn_t = tg[sim.argmax(1)]
    return float((nn_t == tq).float().mean())


acc_hold = retrieval(Z[~train_mask], tid[~train_mask], Z[train_mask], tid[train_mask])
acc_loo = retrieval(Z[~train_mask], tid[~train_mask], Z[~train_mask], tid[~train_mask], exclude_self=True)
g2 = torch.Generator().manual_seed(5)
with torch.no_grad():
    Pq = P[~train_mask][:512]
    Zq = embed(model, Pq)
    Zp = embed(model, permute_and_scale(Pq, g2))
    shift = (Zq - Zp).norm(dim=1).mean()
    inter = torch.cdist(Z[train_mask][:2000], Z[train_mask][:2000]).mean()
print("held-out seeds -> train gallery top1 (%d-way): %.3f" % (n_tasks, acc_hold))
print("held-out seeds leave-one-out top1: %.3f" % acc_loo)
print("perm+scale shift %.4f vs mean inter-net dist %.4f ratio %.3f" % (shift, inter, shift / inter))
torch.save({"state": model.state_dict(), "kind": kind, "h": H, "emb": EMB, "mu": mu, "sd": sd, "Z_train": Z[train_mask], "tid_train": tid[train_mask], "acc_hold": acc_hold, "acc_loo": acc_loo}, out)
