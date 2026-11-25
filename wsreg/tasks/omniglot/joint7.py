import os
import sys
import time
import torch
import torch.nn.functional as Fn
from wsreg.data.augmentations import handwriting_aug
from wsreg.data.image_classification import load_data, random_shift
from wsreg.models.weight_mlp import D_IN, N_PARAMS, forward, forward_drop, init_params
from wsreg.regularizers.fdet import DetFS, gn_project, jacobian_spectrum
from wsreg.regularizers.fnet import count_params
from wsreg.tasks.classifier_training import N_TRAIN_POS, auroc

data_path = sys.argv[1]
d = int(sys.argv[2])
out_prefix = sys.argv[3]
DROP = float(sys.argv[4])
AUG = int(sys.argv[5])
n_tasks = int(sys.argv[6]) if len(sys.argv) > 6 else 80
S = int(sys.argv[7]) if len(sys.argv) > 7 else 6
SB = int(sys.argv[8]) if len(sys.argv) > 8 else 4
STEPS = int(sys.argv[9]) if len(sys.argv) > 9 else 300
N_VAL = int(sys.argv[10]) if len(sys.argv) > 10 else 40
RMODE = sys.argv[11] if len(sys.argv) > 11 else "rand"
LAM_O = float(sys.argv[12]) if len(sys.argv) > 12 else 1.0
N_ORTH = 8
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
val_ids = perm[300:300 + N_VAL].tolist()
train_mask = torch.zeros(x.shape[0], dtype=torch.bool)
for c in range(964):
    idx = (y == c).nonzero().squeeze(1)
    train_mask[idx[:N_TRAIN_POS]] = True
pool_mask = train_mask & torch.isin(y, perm[:300].clone())
pool_x, pool_y = x[pool_mask], y[pool_mask]
x_pos = torch.stack([x[(y == c) & train_mask] for c in task_ids])
x_pos_test = torch.stack([x[(y == c) & ~train_mask] for c in task_ids])
xv_pos = torch.stack([x[(y == c) & train_mask] for c in val_ids])
neg_test = x[~train_mask & torch.isin(y, perm[:300].clone())]
neg_test = neg_test[torch.randperm(neg_test.shape[0], generator=torch.Generator().manual_seed(9))[:500]]

gen = torch.Generator().manual_seed(1000)
PG = torch.cat([init_params(S, torch.Generator().manual_seed(1000 + c)) for c in task_ids]).view(n_tasks, S, N_PARAMS).requires_grad_(True)
PB = torch.cat([init_params(SB, torch.Generator().manual_seed(2000 + c)) for c in task_ids]).view(n_tasks, SB, N_PARAMS).requires_grad_(True)
opt_g = torch.optim.Adam([PG], lr=3e-3)
opt_b = torch.optim.Adam([PB], lr=3e-3)
model = DetFS(d)
if RMODE == "pca":
    U, Sv, Vh = torch.linalg.svd(pool_x.view(-1, D_IN)[torch.randperm(pool_x.shape[0], generator=torch.Generator().manual_seed(4))[:3000]].float(), full_matrices=False)
    with torch.no_grad():
        model.R.copy_(Vh[:model.R.shape[1]].T)
    print("R = top-%d principal directions of training images (uncentered), explained %.3f" % (model.R.shape[1], float((Sv[:model.R.shape[1]] ** 2).sum() / (Sv ** 2).sum())), flush=True)
opt_F = torch.optim.Adam(model.parameters(), lr=1e-3)
print("DetFS d %d | F params %d | f params %d | good nets %d bad nets %d | steps %d | dropout %.2f aug %d" % (d, count_params(model), N_PARAMS, n_tasks * S, n_tasks * SB, STEPS, DROP, AUG), flush=True)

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


def make_batch(xp, ids, g):
    xb = []
    for t in range(xp.shape[0]):
        idx = torch.randint(0, pool_x.shape[0], (N_NEG * 2,), generator=g)
        idx = idx[pool_y[idx] != ids[t]][:N_NEG]
        xb.append(torch.cat([xp[t], pool_x[idx]], 0))
    xb = torch.stack(xb).view(-1, 28, 28)
    xb = handwriting_aug(xb, g) if AUG else random_shift(xb, g)
    xb = xb.view(xp.shape[0], N_TRAIN_POS + N_NEG, D_IN)
    return xb, torch.cat([xb[:, :2], xb[:, N_TRAIN_POS:]], 1)


def weights(npos):
    yb = torch.cat([torch.ones(npos), torch.zeros(N_NEG)])
    w = torch.where(yb > 0.5, torch.full_like(yb, N_NEG / npos), torch.ones_like(yb))
    return yb, w


yg, wg = weights(N_TRAIN_POS)
ybad, wbad = weights(2)


def data_step(P, opt, xb, yb, w, g):
    opt.zero_grad()
    tot, nch = 0.0, 0
    for a in range(0, P.shape[0], CHUNK):
        lg = forward_drop(P[a:a + CHUNK], xb[a:a + CHUNK].unsqueeze(1), g, DROP)
        l = Fn.binary_cross_entropy_with_logits(lg, yb.expand_as(lg), reduction="none")
        l = (l * w).sum(-1) / w.sum()
        l.sum().backward()
        tot += float(l.detach().mean())
        nch += 1
    opt.step()
    return tot / nch


def orth_loss(P):
    Pv = P.detach().clone().requires_grad_(True)
    out = model(Pv)
    rows = [torch.autograd.grad(out[:, k].sum(), Pv, create_graph=True)[0] for k in range(out.shape[1])]
    J = torch.stack(rows, 1)
    G = J @ J.transpose(1, 2)
    dg = torch.diagonal(G, dim1=1, dim2=2).clamp_min(1e-12)
    C = G / torch.sqrt(dg[:, :, None] * dg[:, None, :])
    k = C.shape[1]
    off = (C ** 2).sum((1, 2)) - (torch.diagonal(C, dim1=1, dim2=2) ** 2).sum(1)
    lo = off / (k * (k - 1))
    ln = torch.log(dg).var(1)
    with torch.no_grad():
        s = torch.linalg.svdvals(J)
        pr = (s ** 2).sum(1) ** 2 / (s ** 4).sum(1)
    return lo.mean() + 0.1 * ln.mean(), float(lo.mean()), float(pr.mean())


ORTH_STATS = [0.0, 0.0]


def f_step(good, bad, n=256, with_orth=False):
    gi = torch.randint(0, good.shape[0], (n,), generator=gen)
    bi = torch.randint(0, bad.shape[0], (n,), generator=gen)
    zg = model(good[gi])
    zb = model(bad[bi])
    lg = (zg ** 2).sum(1).mean()
    lb = (Fn.relu(MARGIN - zb.norm(dim=1)) ** 2).mean()
    tot = lg + lb
    if with_orth and LAM_O > 0:
        oi = torch.randint(0, good.shape[0], (N_ORTH,), generator=gen)
        lo, c2, pr = orth_loss(good[oi])
        tot = tot + LAM_O * lo
        ORTH_STATS[0], ORTH_STATS[1] = c2, pr
    opt_F.zero_grad()
    tot.backward()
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
    xg, xbad = make_batch(x_pos, task_ids, gen)
    bce_g = data_step(PG, opt_g, xg, yg, wg, gen)
    bce_b = data_step(PB, opt_b, xbad, ybad, wbad, gen)
    good_pre = PG.detach().view(-1, N_PARAMS).clone()
    rec = {"step": step, "bce_good": bce_g, "bce_bad": bce_b}
    if step >= WARM_P and step % PROJ_EVERY == 0:
        Pn, rb, ra, rel = gn_project(model, good_pre, iters=CG)
        with torch.no_grad():
            PG.copy_(Pn.view(n_tasks, S, N_PARAMS))
        rec.update({"proj_before": float(rb.mean()), "proj_after": float(ra.mean()), "proj_rel_step": float(rel.mean())})
    if step >= WARM_F:
        bad_now = PB.detach().view(-1, N_PARAMS)
        for q in range(F_STEPS):
            fg, fb = f_step(good_pre, bad_now, with_orth=(q == 0))
        rec.update({"F_good": fg, "F_bad": fb, "orth_cos2": ORTH_STATS[0], "orth_pr": ORTH_STATS[1]})
    if step % 10 == 0 or step == STEPS - 1:
        msg = "step %d bce good %.4f bad %.4f" % (step, bce_g, bce_b)
        if "F_good" in rec:
            msg += " | |F| good %.3f bad %.3f | mean cos^2 of grad Fi,Fj %.3f, participation ratio %.1f of %d" % (rec["F_good"], rec["F_bad"], rec["orth_cos2"], rec["orth_pr"], d)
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

meta = {"state": model.state_dict(), "d": d, "h": 64, "cls": "S", "log": log, "drop": DROP, "aug": AUG, "rmode": RMODE, "lam_orth": LAM_O}
torch.save(meta, out_prefix + "_F.pt")
torch.save({"PG": PG.detach(), "PB": PB.detach(), "task_ids": task_ids}, out_prefix + "_zoo.pt")

model.eval()
gv = torch.Generator().manual_seed(3000)
VG = torch.cat([init_params(4, torch.Generator().manual_seed(3000 + c)) for c in val_ids]).view(N_VAL, 4, N_PARAMS).requires_grad_(True)
VB = torch.cat([init_params(4, torch.Generator().manual_seed(4000 + c)) for c in val_ids]).view(N_VAL, 4, N_PARAMS).requires_grad_(True)
og = torch.optim.Adam([VG], lr=3e-3)
ob = torch.optim.Adam([VB], lr=3e-3)
for step in range(STEPS):
    xg, xbad = make_batch(xv_pos, val_ids, gv)
    data_step(VG, og, xg, yg, wg, gv)
    data_step(VB, ob, xbad, ybad, wbad, gv)
good_v = VG.detach().view(-1, N_PARAMS)
bad_v = VB.detach().view(-1, N_PARAMS)
with torch.no_grad():
    ng = model(good_v).norm(dim=1)
    nb = model(bad_v).norm(dim=1)
sep = auroc(torch.cat([ng, nb]), torch.cat([torch.zeros(len(ng)), torch.ones(len(nb))]))
print("held-out %d tasks, same pipeline, no projection: |F| good (16-shot) %.3f, bad (2-shot) %.3f, AUROC bad-vs-good by |F| %.3f" % (N_VAL, ng.mean(), nb.mean(), sep), flush=True)
sp = jacobian_spectrum(model, good_v[:4])
print("Jacobian dF/dw on 4 held-out good nets: participation ratio %s, singular values > 1%% of max: %s (of d=%d)" % ([round(s[0], 1) for s in sp], [s[1] for s in sp], d), flush=True)
spb = jacobian_spectrum(model, bad_v[:4])
print("Jacobian dF/dw on 4 held-out bad nets: participation ratio %s, singular values > 1%% of max: %s" % ([round(s[0], 1) for s in spb], [s[1] for s in spb]), flush=True)
meta["heldout"] = {"F_good": float(ng.mean()), "F_bad": float(nb.mean()), "sep_auroc": sep, "jac_pr": [s[0] for s in sp], "jac_nz": [s[1] for s in sp], "jac_sv": [s[2].tolist() for s in sp], "jac_pr_bad": [s[0] for s in spb], "jac_sv_bad": [s[2].tolist() for s in spb]}
torch.save(meta, out_prefix + "_F.pt")
print("done %.0fs" % (time.time() - t0), flush=True)
