import sys
import json
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1]
out = sys.argv[2]
r = json.load(open(src))
npos, E = r["npos"], r["E"]
C = r["curves"]
labels = {"b0": "без регуляризации (b0)", "l2:30": "L2, λ=30", "l2:300": "L2, λ=300", "b3head": "бэкбон (учится голова)",
          "proj:runs/j3_d8_F.pt": "F-проекция, d=8", "proj:runs/j3_d32_F.pt": "F-проекция, d=32", "proj:runs/j3_d128_F.pt": "F-проекция, d=128"}
methods = [m for m in labels if m in C]
TR, VA = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def stats(arr):
    t = torch.tensor(arr)
    m = t.mean(1)
    ci = 1.96 * t.std(1) / t.shape[1] ** 0.5
    return m.numpy(), (m - ci).numpy(), (m + ci).numpy()


n = len(methods)
fig, axes = plt.subplots(2, n, figsize=(3.3 * n + 1.5, 8.2), sharey="row", sharex=True)
for j, m in enumerate(methods):
    c = C[m]
    s = c["step"]
    for row, metric in enumerate(["auc", "bce"]):
        ax = axes[row, j]
        for split, col in [("train", TR), ("val", VA)]:
            mu, lo, hi = stats(c[split + "_" + metric])
            ax.fill_between(s, lo, hi, color=col, alpha=0.18, linewidth=0)
            ax.plot(s, mu, color=col, linewidth=2)
            if j == 0:
                ax.annotate(split, (s[-1], mu[-1]), xytext=(4, 0), textcoords="offset points", color=INK, fontsize=12, va="center")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if row == 0:
            ax.set_title(labels[m], fontsize=13, fontweight="bold", color=INK)
            va_end = stats(c["val_auc"])[0][-1]
            best = stats(c["val_auc"])[0].max()
            ax.text(0.97, 0.05, "val в конце %.3f\nмакс. %.3f" % (va_end, best), transform=ax.transAxes, ha="right", va="bottom", fontsize=11, color=INK)
        if row == 1:
            ax.set_xlabel("шаг обучения", fontsize=12)
            ax.set_yscale("log")
axes[0, 0].set_ylabel("AUROC", fontsize=13)
axes[1, 0].set_ylabel("BCE (лог. шкала)", fontsize=13)
from matplotlib.lines import Line2D
fig.legend([Line2D([0], [0], color=TR, lw=2), Line2D([0], [0], color=VA, lw=2)],
           ["train: %d обучающих картинок символа против 1000 картинок пула отрицательных" % npos,
            "val: %d отложенных картинок символа против 1000 незнакомых символов" % (20 - npos)],
           loc="upper center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Кривые обучения на %d картинках символа: среднее по %d эпизодам (40 незнакомых символов × 2), полоса - 95%% интервал" % (npos, E), fontsize=15, fontweight="bold", y=0.995)
plt.tight_layout(rect=(0, 0, 1, 0.92))
plt.savefig(out, dpi=100)

fig2, ax = plt.subplots(1, 1, figsize=(11, 6.5))
cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
for m, col in zip(methods, cols):
    mu, lo, hi = stats(C[m]["val_auc"])
    ax.plot(C[m]["step"], mu, color=col, linewidth=2, label=labels[m])
ax.set_xlabel("шаг обучения")
ax.set_ylabel("val AUROC")
ax.grid(True, color=GRID, linewidth=0.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=12, loc="lower right")
ax.set_title("Val AUROC всех групп на одном графике, %d картинок символа" % npos, fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig(out.replace(".png", "_val_all.png"), dpi=100)
print("saved", out)
