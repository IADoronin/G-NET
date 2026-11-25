import sys
import torch
from wsreg.models.weight_mlp import N_PARAMS, SHAPES, unflatten
from wsreg.regularizers.fdet import load_detector

Fm = load_detector(sys.argv[1])
z = torch.load(sys.argv[2])
P = z["PG"].reshape(-1, N_PARAMS)[:int(sys.argv[3]) if len(sys.argv) > 3 else 4]
Pv = P.clone().requires_grad_(True)
out = Fm(Pv)
rows = [torch.autograd.grad(out[:, k].sum(), Pv, retain_graph=True)[0] for k in range(out.shape[1])]
J = torch.stack(rows, 1)
bounds = []
o = 0
for n, s in SHAPES:
    k = 1
    for q in s:
        k *= q
    bounds.append((n, o, o + k))
    o += k
for i in range(J.shape[0]):
    U, S, Vh = torch.linalg.svd(J[i], full_matrices=False)
    v = Vh[0]
    fr = {n: float((v[a:b] ** 2).sum()) for n, a, b in bounds}
    w = unflatten(P[i])
    n1 = (w["W1"] ** 2).sum(1).add(w["b1"] ** 2).sqrt()
    top = v[:64 * 784].view(64, 784).pow(2).sum(1) + v[64 * 784:64 * 785].pow(2)
    j = int(top.argmax())
    print("net %d | s1/s2 %.1f | top dir mass: %s | top layer-1 neuron %d norm %.3f (median %.3f), its share %.2f" % (
        i, float(S[0] / S[1]), " ".join("%s %.2f" % (k, fr[k]) for k in fr), j, float(n1[j]), float(n1.median()), float(top[j] / top.sum().clamp_min(1e-12))))
