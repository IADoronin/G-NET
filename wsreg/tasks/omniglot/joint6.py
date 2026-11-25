import os
import sys
import time
import json
import torch
import torch.nn.functional as Fn
from wsreg.data.augmentations import handwriting_aug
from wsreg.data.image_classification import load_data, random_shift
from wsreg.models.weight_mlp import D_IN, N_PARAMS, forward, init_params
from wsreg.regularizers.fdet import DetFS, gn_project, load_detector
from wsreg.regularizers.fnet import count_params
from wsreg.tasks.classifier_training import N_TRAIN_POS, auroc

data_path = sys.argv[1]
init_F = sys.argv[2]
out_prefix = sys.argv[3]
n_tasks = int(sys.argv[4]) if len(sys.argv) > 4 else 48
S = int(sys.argv[5]) if len(sys.argv) > 5 else 4
STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else 450
LR_F = float(sys.argv[7]) if len(sys.argv) > 7 else 3e-4
CONS = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0
NPOS = 2
CG = 4
N_NEG = 128
N_VNEG = 256
EPS = 1e-5

torch.manual_seed(0)
dd = load_data(data_path)
x, y = dd["x_bg"], dd["y_bg"]
perm = torch.randperm(964, generator=torch.Generator().manual_seed(1))
GROUPS = 4
PERIOD = int(os.environ.get("PERIOD", "150"))
pool_ids = perm[:300].tolist()
next_id = n_tasks
task_ids = perm[:n_tasks].tolist()
train_mask = torch.zeros(x.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (y == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
pool_mask = train_mask & torch.isin(y, perm[:300].clone())
pool_x, pool_y = x[pool_mask], y[pool_mask]
x_tr = torch.stack([x[(y == c) & train_mask] for c in task_ids])
x_pos = x_tr[:, :NPOS].clone()
x_meta = x_tr[:, NPOS:].clone()
x_hold = torch.stack([x[(y == c) & ~train_mask] for c in task_ids])
neg_test = x[~train_mask & torch.isin(y, perm[:300].clone())]
neg_test = neg_test[torch.randperm(neg_test.shape[0], generator=torch.Generator().manual_seed(9))[:500]]

src = torch.load(init_F)
model = DetFS(src["d"], h=src.get("h", 64))
model.load_state_dict(src["state"])
opt_F = torch.optim.Adam(model.parameters(), lr=LR_F)
init = torch.cat([init_params(S, torch.Generator().manual_seed(5000 + c)) for c in task_ids]).view(n_tasks, S, N_PARAMS)
PP = init.clone().requires_grad_(True)
PC = init.clone().requires_grad_(True)
class RowAdam:
    def __init__(self, P):
        self.P = P
        self.m = torch.zeros_like(P)
        self.v = torch.zeros_like(P)
        self.t = torch.zeros(P.shape[:2])

    def zero_grad(self):
        self.P.grad = None

    @torch.no_grad()
    def step(self):
        g = self.P.grad
        self.t += 1
        self.m.mul_(0.9).add_(0.1 * g)
        self.v.mul_(0.999).add_(0.001 * g * g)
        mh = self.m / (1 - 0.9 ** self.t)[..., None]
        vh = self.v / (1 - 0.999 ** self.t)[..., None]
        self.P.sub_(3e-3 * mh / (vh.sqrt() + 1e-8))

    @torch.no_grad()
    def reset(self, rows):
        self.m[rows] = 0
        self.v[rows] = 0
        self.t[rows] = 0


opt_p = RowAdam(PP)
opt_c = RowAdam(PC)
gen = torch.Generator().manual_seed(7)
print("consistency weight %.2f" % CONS, flush=True)
print("meta-F from %s | d %d | F params %d | tasks %d x %d projected + %d control nets | %d positives | steps %d | lr_F %.0e" % (init_F, src["d"], count_params(model), n_tasks, S, S, NPOS, STEPS, LR_F), flush=True)
yb = torch.cat([torch.ones(NPOS), torch.zeros(N_NEG)])
wb = torch.where(yb > 0.5, torch.full_like(yb, N_NEG / NPOS), torch.ones_like(yb))


def train_batch():
    xb = []
    for t in range(n_tasks):
        idx = torch.randint(0, pool_x.shape[0], (N_NEG * 2,), generator=gen)
        idx = idx[pool_y[idx] != task_ids[t]][:N_NEG]
        xb.append(torch.cat([x_pos[t], pool_x[idx]], 0))
    xb = handwriting_aug(torch.stack(xb).view(-1, 28, 28), gen)
    return xb.view(n_tasks, NPOS + N_NEG, D_IN)


def meta_batch():
    xn = []
    for t in range(n_tasks):
        idx = torch.randint(0, pool_x.shape[0], (N_VNEG * 2,), generator=gen)
        idx = idx[pool_y[idx] != task_ids[t]][:N_VNEG]
        xn.append(pool_x[idx])
    return x_meta.reshape(n_tasks, -1, D_IN), torch.stack(xn).view(n_tasks, N_VNEG, D_IN)


def data_step(P, opt, xb):
    lg = forward(P, xb.unsqueeze(1))
    l = (Fn.binary_cross_entropy_with_logits(lg, yb.expand_as(lg), reduction="none") * wb).sum(-1) / wb.sum()
    opt.zero_grad()
    l.sum().backward()
    opt.step()
    return float(l.detach().mean())


def meta_loss(P, xp, xn):
    lp = forward(P, xp.unsqueeze(1))
    ln = forward(P, xn.unsqueeze(1))
    return 0.5 * (Fn.softplus(-lp).mean(-1) + Fn.softplus(ln).mean(-1))


def meta_step(Pstar, xp, xn):
    Pv = Pstar.detach().clone().requires_grad_(True)
    L = meta_loss(Pv.view(n_tasks, S, N_PARAMS), xp, xn)
    g = torch.autograd.grad(L.sum(), Pv)[0]
    P2 = Pstar.detach().clone().requires_grad_(True)
    out = model(P2)
    v = torch.zeros_like(out, requires_grad=True)
    gg = torch.autograd.grad(out, P2, v, create_graph=True)[0]

    def JT(a):
        return torch.autograd.grad(out, P2, a, retain_graph=True)[0]

    def Jv(u):
        return torch.autograd.grad(gg, v, u, retain_graph=True)[0]

    rhs = Jv(g).detach()
    b = torch.zeros_like(rhs)
    r = rhs.clone()
    p = r.clone()
    rs = (r * r).sum(1)
    for _ in range(CG):
        Ap = Jv(JT(p)) + EPS * p
        al = rs / (p * Ap).sum(1).clamp_min(1e-20)
        b = b + al[:, None] * p
        r = r - al[:, None] * Ap
        rn = (r * r).sum(1)
        p = r + (rn / rs.clamp_min(1e-20))[:, None] * p
        rs = rn
    opt_F.zero_grad()
    cons = (out ** 2).sum(1).mean()
    (-(out * b.detach()).sum() / n_tasks + CONS * cons).backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt_F.step()
    return float(L.mean()), float(gn)


@torch.no_grad()
def hold_auc(P):
    a = []
    for t in range(n_tasks):
        xb = torch.cat([x_hold[t], neg_test], 0).view(-1, D_IN)
        lab = torch.cat([torch.ones(x_hold.shape[1]), torch.zeros(neg_test.shape[0])])
        lg = forward(P[t], xb)
        a.append(auroc(lg.mean(0), lab))
    return torch.tensor(a)


t0 = time.time()
log = []
seen = set(task_ids)
for step in range(STEPS):
    for gi in range(GROUPS):
        off = gi * PERIOD // GROUPS
        if step > 0 and step >= off and (step - off) % PERIOD == 0:
            rows = list(range(gi * n_tasks // GROUPS, (gi + 1) * n_tasks // GROUPS))
            for r in rows:
                c = pool_ids[next_id % len(pool_ids)]
                next_id += 1
                task_ids[r] = c
                seen.add(c)
                xt = x[(y == c) & train_mask]
                x_pos[r] = xt[:NPOS]
                x_meta[r] = xt[NPOS:]
                x_hold[r] = x[(y == c) & ~train_mask]
                p0 = init_params(S, torch.Generator().manual_seed(5000 + c + 7919 * next_id))
                with torch.no_grad():
                    PP[r] = p0
                    PC[r] = p0
            opt_p.reset(rows)
            opt_c.reset(rows)
    xb = train_batch()
    bp = data_step(PP, opt_p, xb)
    bc = data_step(PC, opt_c, xb)
    Pn, rb, ra, rel = gn_project(model, PP.detach().view(-1, N_PARAMS), iters=CG)
    with torch.no_grad():
        PP.copy_(Pn.view(n_tasks, S, N_PARAMS))
    xp, xn = meta_batch()
    with torch.no_grad():
        lc = float(meta_loss(PC.detach(), xp, xn).mean())
    lp, gnorm = meta_step(PP.detach().view(-1, N_PARAMS), xp, xn)
    rec = {"step": step, "bce_proj": bp, "bce_ctrl": bc, "meta_proj": lp, "meta_ctrl": lc, "F_before": float(rb.mean()), "F_after": float(ra.mean()), "rel_step": float(rel.mean()), "gnorm": gnorm}
    if step % 25 == 0 or step == STEPS - 1:
        ap, ac = hold_auc(PP.detach()), hold_auc(PC.detach())
        d = ap - ac
        rec.update({"hold_proj": float(ap.mean()), "hold_ctrl": float(ac.mean()), "hold_diff": float(d.mean()), "hold_diff_ci": float(1.96 * d.std() / len(d) ** 0.5)})
        print("step %d | train BCE proj %.4f ctrl %.4f | loss on other 14 images proj %.4f ctrl %.4f | |F| %.4f -> %.4f, step %.4f of |w| | |grad F| %.3f | held-out AUROC proj %.4f ctrl %.4f diff %+.4f ± %.4f | t %.0fs" % (
            step, bp, bc, lp, lc, rec["F_before"], rec["F_after"], rec["rel_step"], gnorm, ap.mean(), ac.mean(), d.mean(), rec["hold_diff_ci"], time.time() - t0), flush=True)
    log.append(rec)
    if step % 50 == 49 or step == STEPS - 1:
        torch.save({"state": model.state_dict(), "d": src["d"], "h": src.get("h", 64), "cls": "S", "log": log, "init_F": init_F}, out_prefix + "_F.pt")
        json.dump(log, open(out_prefix + "_log.json", "w"))
print("done %.0fs | distinct symbols seen %d" % (time.time() - t0, len(seen)), flush=True)
