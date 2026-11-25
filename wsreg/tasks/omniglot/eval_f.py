import sys
import torch
from wsreg.regularizers.fnet import InvariantF, PlainF

f_path = sys.argv[1]
zoo_path = sys.argv[2]
fz = torch.load(f_path)
z = torch.load(zoo_path)
P, task = z["P"], z["task"]
model = InvariantF(h=fz.get("h", 16), emb=fz.get("emb", 32)) if fz["kind"] == "inv" else PlainF()
model.load_state_dict(fz["state"])
model.eval()


def embed(p):
    if fz["kind"] == "plain":
        return model((p - fz["mu"]) / fz["sd"])
    return model(p)


def loo(Z, t, k=1):
    Z = torch.nn.functional.normalize(Z, dim=1)
    sim = Z @ Z.t()
    sim.fill_diagonal_(-2)
    if k == 1:
        return float((t[sim.argmax(1)] == t).float().mean())
    top = t[sim.topk(k, dim=1).indices]
    votes = torch.stack([(top == c).sum(1) for c in t.unique()], 1)
    pred = t.unique()[votes.argmax(1)]
    return float((pred == t).float().mean())


with torch.no_grad():
    Z = torch.cat([embed(P[i:i + 512]) for i in range(0, P.shape[0], 512)])
n_tasks = len(task.unique())
n_seeds = P.shape[0] // n_tasks
print("%s on %s: %d tasks x %d seeds" % (fz["kind"], zoo_path, n_tasks, n_seeds))
print("  F embedding  LOO top1: %.3f  kNN(5): %.3f" % (loo(Z, task), loo(Z, task, 5)))
Pc = (P - P.mean(0)) / (P.std(0) + 1e-6)
print("  raw weights  LOO top1: %.3f  kNN(5): %.3f" % (loo(Pc, task), loo(Pc, task, 5)))
print("  chance: %.3f" % (1.0 / n_tasks))
sil_in = torch.cdist(Z, Z)
same = task.unique()
intra = torch.stack([sil_in[task == c][:, task == c].mean() for c in same]).mean()
inter = sil_in.mean()
print("  mean intra-task dist %.3f / mean overall dist %.3f = %.3f" % (intra, inter, intra / inter))
