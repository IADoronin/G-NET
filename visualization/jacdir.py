import sys
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wsreg.data.image_classification import load_data
from wsreg.models.weight_mlp import N_PARAMS
from wsreg.regularizers.fdet import load_detector

Fm = load_detector(sys.argv[1])
P = torch.load(sys.argv[2])["PG"].reshape(-1, N_PARAMS)[:4]
d = load_data("/home/claude/data/omniglot28.pt")
mean_img = d["x_bg"].reshape(-1, 784).float().mean(0)
Pv = P.clone().requires_grad_(True)
out = Fm(Pv)
rows = [torch.autograd.grad(out[:, k].sum(), Pv, retain_graph=True)[0] for k in range(out.shape[1])]
J = torch.stack(rows, 1)
pats = []
for i in range(4):
    U, S, Vh = torch.linalg.svd(J[i], full_matrices=False)
    V1 = Vh[0][:64 * 784].view(64, 784)
    u, s, vh = torch.linalg.svd(V1, full_matrices=False)
    pat = vh[0]
    cm = float(torch.nn.functional.cosine_similarity(pat, mean_img, dim=0))
    cc = float(torch.nn.functional.cosine_similarity(pat, torch.ones(784), dim=0))
    print("net %d | top W1 direction: share of 1st pixel pattern %.2f | cos with mean image %.2f | cos with constant %.2f" % (i, float(s[0] ** 2 / (s ** 2).sum()), cm, cc))
    pats.append(pat * (1 if float(pat.sum()) >= 0 else -1))
fig, axs = plt.subplots(1, 5, figsize=(15, 3.4))
for i in range(4):
    m = float(pats[i].abs().max())
    axs[i].imshow(pats[i].view(28, 28), cmap="RdBu_r", vmin=-m, vmax=m)
    axs[i].set_title("сеть %d" % i, fontsize=13)
axs[4].imshow(mean_img.view(28, 28), cmap="gray_r")
axs[4].set_title("средняя картинка", fontsize=13)
for a in axs:
    a.axis("off")
fig.tight_layout()
fig.savefig(sys.argv[3], dpi=110)
