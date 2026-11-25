import os
import sys
import time
import torch
import torch.nn.functional as Fn
from wsreg.data.image_classification import load_data, random_shift
from wsreg.models.weight_mlp import D_IN, N_PARAMS, forward, init_params
from wsreg.regularizers.fdet import DetF, gn_project, jacobian_spectrum
from wsreg.regularizers.fnet import count_params
from wsreg.tasks.classifier_training import N_TRAIN_POS, auroc, train_classifiers

data_path = sys.argv[1]
d = int(sys.argv[2])
out_prefix = sys.argv[3]
n_tasks = int(sys.argv[4]) if len(sys.argv) > 4 else 80
S = int(sys.argv[5]) if len(sys.argv) > 5 else 6
SB = int(sys.argv[6]) if len(sys.argv) > 6 else 4
STEPS = int(sys.argv[7]) if len(sys.argv) > 7 else 200
WARM_F = 40
WARM_P = 60
F_STEPS = 3
PROJ_EVERY = 2
CG = 4
N_NEG = 128
CHUNK = 20
MARGIN = 1.0

torch.manual_seed(0)
dd = load_data(data_path)
x, y = dd["x_bg"], dd["y_bg"]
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
PG = torch.cat([init_params(S, torch.Generator().manual_seed(1000 + c)) for c in task_ids]).view(n_tasks, S, N_PARAMS).requires_grad_(True)
PB = torch.cat([init_params(SB, torch.Generator().manual_seed(2000 + c)) for c in task_ids]).view(n_tasks, SB, N_PARAMS).requires_grad_(True)
opt_g = torch.optim.Adam([PG], lr=3e-3)
opt_b = torch.optim.Adam([PB], lr=3e-3)
model = DetF(d)
opt_F = torch.optim.Adam(model.parameters(), lr=1e-3)
print("d %d | F params %d | f params %d | good nets %d bad nets %d | steps %d" % (d, count_params(model), N_PARAMS, n_tasks * S, n_tasks * SB, STEPS), flush=True)

ckpt_path = out_prefix + "_ckpt.pt"
start = 0
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path)
    with torch.no_grad():
        PG.copy_(ck["PG"])
        PB.copy_(ck["PB"])
    opt_g.load_state_dict(ck["opt_g"])
    opt_b.load_state_dict(ck["opt_b"])
    model.load_state_dict(ck["model"])
    opt_F.load_state_dict(ck["opt_F"])
    gen.set_state(ck["gen"])
    start = ck["step"] + 1
    print("resumed from step", start, flush=True)


def batches():
    xb = []
    for t in range(n_tasks):
        idx = torch.randint(0, pool_x.shape[0], (N_NEG * 2,), generator=gen)
        idx = idx[pool_y[idx] != task_ids[t]][:N_NEG]
        xb.append(torch.cat([x_pos[t], pool_x[idx]], 0))
    xb = random_shift(torch.stack(xb).view(-1, 28, 28), gen).view(n_tasks, N_TRAIN_POS + N_NEG, D_IN)
    xg = xb
    xbad = torch.cat([xb[:, :2], xb[:, N_TRAIN_POS:]], 1)
    return xg, xbad


def weights(npos):
    yb = torch.cat([torch.ones(npos), torch.zeros(N_NEG)])
    w = torch.where(yb > 0.5, torch.full_like(yb, N_NEG / npos), torch.ones_like(yb))
    return yb, w


yg, wg = weights(N_TRAIN_POS)
ybad, wbad = weights(2)


def data_step(P, opt, xb, yb, w):
    opt.zero_grad()
    tot, nch = 0.0, 0
    for a in range(0, n_tasks, CHUNK):
        lg = forward(P[a:a + CHUNK], xb[a:a + CHUNK].unsqueeze(1))
        l = Fn.binary_cross_entropy_with_logits(lg, yb.expand_as(lg), reduction="none")
        l = (l * w).sum(-1) / w.sum()
        l.sum().backward()
        tot += float(l.detach().mean())
        nch += 1
    opt.step()
    return tot / nch


def f_step(good, bad, n=256):
    gi = torch.randint(0, good.shape[0], (n,), generator=gen)
    bi = torch.randint(0, bad.shape[0], (n,), generator=gen)
    zg = model(good[gi])
    zb = model(bad[bi])
    lg = (zg ** 2).sum(1).mean()
    lb = (Fn.relu(MARGIN - zb.norm(dim=1)) ** 2).mean()
    opt_F.zero_grad()
    (lg + lb).backward()
    opt_F.step()
    return float(zg.norm(dim=1).mean()), float(zb.norm(dim=1).mean())


@torch.no_grad()
def eval_auc(P, sample=30):
    ts = torch.randperm(n_tasks, generator=torch.Generator().manual_seed(5))[:sample]
    aucs = []
    for t in ts:
        xb = torch.cat([x_pos_test[t], neg_test], 0).view(-1, D_IN)
        yb = torch.cat([torch.ones(x_pos_test.shape[1]), torch.zeros(neg_test.shape[0])])
        lg = forward(P[t], xb)
        aucs += [auroc(lg[s], yb) for s in range(P.shape[1])]
    return sum(aucs) / len(aucs)


t0 = time.time()
log = []
for step in range(start, STEPS):
    xg, xbad = batches()
    bce_g = data_step(PG, opt_g, xg, yg, wg)
    bce_b = data_step(PB, opt_b, xbad, ybad, wbad)
    good_pre = PG.detach().view(-1, N_PARAMS).clone()
    rec = {"step": step, "bce_good": bce_g, "bce_bad": bce_b}
    if step >= WARM_P and step % PROJ_EVERY == 0:
        Pn, rb, ra, rel = gn_project(model, good_pre, iters=CG)
        with torch.no_grad():
            PG.copy_(Pn.view(n_tasks, S, N_PARAMS))
        rec.update({"proj_before": float(rb.mean()), "proj_after": float(ra.mean()), "proj_rel_step": float(rel.mean())})
    if step >= WARM_F:
        bad_now = PB.detach().view(-1, N_PARAMS)
        for _ in range(F_STEPS):
            fg, fb = f_step(good_pre, bad_now)
        rec.update({"F_good": fg, "F_bad": fb})
    if step % 10 == 0 or step == STEPS - 1:
        msg = "step %d bce good %.4f bad %.4f" % (step, bce_g, bce_b)
        if "F_good" in rec:
            msg += " | |F| good %.3f bad %.3f" % (rec["F_good"], rec["F_bad"])
        if "proj_before" in rec:
            msg += " | proj %.3f -> %.3f, step %.4f of |w|" % (rec["proj_before"], rec["proj_after"], rec["proj_rel_step"])
        if step % 40 == 0 or step == STEPS - 1:
            rec["auc_good"] = eval_auc(PG.detach())
            rec["auc_bad"] = eval_auc(PB.detach())
            msg += " | test AUROC good %.4f bad %.4f" % (rec["auc_good"], rec["auc_bad"])
        msg += " | t %.0fs" % (time.time() - t0)
        print(msg, flush=True)
    log.append(rec)
    if step % 20 == 19:
        torch.save({"PG": PG.detach(), "PB": PB.detach(), "opt_g": opt_g.state_dict(), "opt_b": opt_b.state_dict(), "model": model.state_dict(), "opt_F": opt_F.state_dict(), "gen": gen.get_state(), "step": step}, ckpt_path)

torch.save({"state": model.state_dict(), "d": d, "h": 64, "log": log}, out_prefix + "_F.pt")
torch.save({"PG": PG.detach(), "PB": PB.detach(), "task_ids": task_ids}, out_prefix + "_zoo.pt")

model.eval()
val_ids = perm[300:340].tolist()
good_v, bad_v = [], []
for c in val_ids:
    xp = x[(y == c) & train_mask]
    neg = pool_x[pool_y != c]
    good_v.append(train_classifiers(xp, neg, 4, seed=3000 + c, steps=200))
    bad_v.append(train_classifiers(xp[:2], neg, 4, seed=4000 + c, steps=200))
good_v = torch.cat(good_v)
bad_v = torch.cat(bad_v)
with torch.no_grad():
    ng = model(good_v).norm(dim=1)
    nb = model(bad_v).norm(dim=1)
sep = auroc(torch.cat([ng, nb]), torch.cat([torch.zeros(len(ng)), torch.ones(len(nb))]))
print("held-out 40 tasks, independently trained: |F| good (16-shot) %.3f, bad (2-shot) %.3f, AUROC bad-vs-good by |F| %.3f" % (ng.mean(), nb.mean(), sep), flush=True)
sp = jacobian_spectrum(model, good_v[:4])
print("Jacobian dF/dw on 4 held-out good nets: participation ratio %s, singular values > 1%% of max: %s (of d=%d)" % ([round(s[0], 1) for s in sp], [s[1] for s in sp], d), flush=True)
torch.save({"state": model.state_dict(), "d": d, "h": 64, "log": log, "heldout": {"F_good": float(ng.mean()), "F_bad": float(nb.mean()), "sep_auroc": sep, "jac_pr": [s[0] for s in sp], "jac_nz": [s[1] for s in sp], "jac_sv": [s[2].tolist() for s in sp]}}, out_prefix + "_F.pt")
print("done %.0fs" % (time.time() - t0), flush=True)
