import sys
import json
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

src = sys.argv[1]
out = sys.argv[2]
r = json.load(open(src))
npos, E = r["npos"], r["E"]
C = r["curves"]
base = {"b0": "без регуляризации", "l2:30": "L2 λ=30", "l2:100": "L2 λ=100", "l2:300": "L2 λ=300", "b3head": "бэкбон", "b3full": "старт из бэкбона,\nучится всё", "gbhead:runs/gbo_sin_h30_body.pt": "G 21× заморожена,\nучится голова", "gbfull:runs/gbo_sin_h30_body.pt": "старт из G 21×,\nучится всё", "gbz:runs/gbo_sin_h30_body.pt": "учится только\nG 21× + голова",
        "proj:runs/j4_d32_F.pt": "новая F d=32\n(слепая к масштабу)", "proj:runs/j4p_d32_F.pt": "новая F d=32\n(PCA-зонды)", "proj1:runs/j4p_d32_F.pt": "новая F (PCA),\nпроекция один раз", "proj:runs/j6_d32_F.pt": "мета-F\n(все сети проецируются)",
        "proj:runs/j3_d8_F.pt": "F-проекция d=8", "proj:runs/j3_d32_F.pt": "старая F d=32", "proj:runs/j3_d128_F.pt": "F-проекция d=128"}
suf = {"aug": "аугментация", "drop": "dropout"}


def label(m):
    p = m.split("+")
    s = base.get(p[0], p[0])
    if len(p) > 1:
        s += "\n+ " + " + ".join(suf[q] if q in suf else "dropout %s" % q[4:] for q in p[1:])
    return s


methods = list(C.keys())
TR, VA = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def stats(arr):
    t = torch.tensor(arr)
    m = t.mean(1)
    ci = 1.96 * t.std(1) / t.shape[1] ** 0.5
    return m.numpy(), (m - ci).numpy(), (m + ci).numpy()


n = len(methods)
W = "картинки" if npos in (2, 3, 4) else "картинок"
W2 = "обучающие картинки" if npos in (2, 3, 4) else "обучающих картинок"
fig, axes = plt.subplots(2, n, figsize=(3.6 * n + 1.2, 8.6), sharey="row", sharex=True, squeeze=False)
for j, m in enumerate(methods):
    c = C[m]
    s = c["step"]
    for row, metric in enumerate(["auc", "bce"]):
        ax = axes[row, j]
        for split, col in [("train", TR), ("val", VA)]:
            mu, lo, hi = stats(c[split + "_" + metric])
            ax.fill_between(s, lo, hi, color=col, alpha=0.18, linewidth=0)
            ax.plot(s, mu, color=col, linewidth=2)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if row == 0:
            ax.set_title(label(m), fontsize=13, fontweight="bold", color=INK)
            v = stats(c["val_auc"])[0]
            ax.text(0.97, 0.04, "val: в конце %.3f\nмаксимум %.3f\n(шаг %d)" % (v[-1], v.max(), s[int(v.argmax())]), transform=ax.transAxes, ha="right", va="bottom", fontsize=11.5, color=INK)
        else:
            ax.set_yscale("log")
            ax.set_xlabel("шаг обучения", fontsize=12)
            v = stats(c["val_bce"])[0]
            ax.text(0.97, 0.96, "val BCE в конце %.2f" % v[-1], transform=ax.transAxes, ha="right", va="top", fontsize=11.5, color=INK)
axes[0, 0].set_ylabel("AUROC", fontsize=13)
axes[1, 0].set_ylabel("BCE, логарифмическая шкала", fontsize=13)
fig.legend([Line2D([0], [0], color=TR, lw=2.5), Line2D([0], [0], color=VA, lw=2.5)],
           ["train: %d %s символа против 1000 картинок пула отрицательных (без искажений)" % (npos, W2),
            "val: %d отложенных картинок символа против 1000 картинок незнакомых символов" % (20 - npos)],
           loc="upper center", ncol=1, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, 0.94))
fig.suptitle("Кривые обучения, %d %s символа. Линия - среднее по %d эпизодам (40 незнакомых символов × %d), полоса - 95%% интервал" % (npos, W, E, E // 40), fontsize=15, fontweight="bold", y=0.995)
plt.tight_layout(rect=(0, 0, 1, 0.86))
plt.savefig(out, dpi=95)
print("saved", out)
