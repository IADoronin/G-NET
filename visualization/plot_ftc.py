import sys
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

files = sys.argv[1].split(",")
out = sys.argv[2]
title = sys.argv[3] if len(sys.argv) > 3 else ""
only = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else None
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#008300", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
LABELS = {"head": "только классификатор (прототип - старт)", "full": "все веса, без штрафа", "gb": "G: только параметры g-сетей", "gbfull": "все 112 тыс. весов, без штрафа, шаг 1e-4"}


def label(f, m):
    tag = f.split("/")[-1].replace(".json", "").replace("ftc_", "")
    if m.startswith("lr:"):
        s = "все веса, без штрафа, шаг %s" % m[3:]
    elif m.startswith("l2sp:"):
        s = "все веса + L2 к предобученным, λ=%s" % m[5:]
    elif m.startswith("gbl2sp:"):
        s = "G-сеть, L2 к исходным, λ=%s" % m[7:]
    elif m.startswith("gblr:"):
        s = "только параметры g-сетей (7 тыс.), шаг %s" % m[5:]
    elif m.startswith("gd"):
        gh = m.split(":")[0][2:] or "30"
        s = "G-добавка к весам (%s тыс. парам.), шаг %s" % ({"30": "6.5", "10": "1.8"}[gh], m.split(":")[1])
    else:
        s = LABELS.get(m, m)
    return s


series = []
for f in files:
    r = json.load(open(f))
    for m, c in r["curves"].items():
        if only and m not in only and (f + ":" + m) not in only:
            continue
        series.append((label(f, m), c))
fig, axs = plt.subplots(2, 3, figsize=(21, 12))
axs = axs.flatten()
panels = [("train_bce", "loss на обучении\n(2 опорные картинки против пула чужих)"), ("val_bce", "loss на проверке\n(18 своих картинок против 1000 чужих)"),
          ("val_auc", "AUROC на проверке"), ("val_ap", "средняя точность (AP) на проверке"),
          ("d:val_auc", "AUROC минус AUROC прототипа (шаг 0)\nпарно по эпизодам, полоса - ±1 ст. ошибка"), ("d:val_ap", "AP минус AP прототипа (шаг 0)\nпарно по эпизодам, полоса - ±1 ст. ошибка")]
for ax, (k, t) in zip(axs, panels):
    for i, (lab, c) in enumerate(series):
        kk = k[2:] if k.startswith("d:") else k
        if kk not in c:
            continue
        v = torch.tensor(c[kk], dtype=torch.float64)
        if k.startswith("d:"):
            v = v - v[0:1]
            ax.axhline(0, color=MUTED, lw=1.2, ls="--")
        mu = v.mean(1)
        se = v.std(1) / v.shape[1] ** 0.5
        ax.fill_between(c["step"], mu - se, mu + se, color=PAL[i % 8], alpha=0.15, linewidth=0)
        ax.plot(c["step"], mu, color=PAL[i % 8], lw=2.2, label=lab, marker="o", ms=4)
    ax.set_title(t, fontsize=14)
    ax.set_xlabel("шаг дообучения", fontsize=13)
    ax.grid(True, color=GRID)
    if k.endswith("bce"):
        ax.set_yscale("log")
axs[0].legend(fontsize=12, loc="upper right", frameon=True, framealpha=0.9)
fig.suptitle(title, fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig(out, dpi=90)
print("saved", out)
