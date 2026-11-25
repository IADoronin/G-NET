import sys
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
files = sys.argv[2:]
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
runs = []
for f in files:
    if os.path.exists(f):
        z = json.load(open(f))
        runs.append(("G %d параметров, сжатие %.0f×" % (z["g_params"], z["body_params"] / z["g_params"]), z))
fig, axs = plt.subplots(2, 4, figsize=(22, 10.5))
panels = [("train_loss", "loss на train\n(кросс-энтропия, 4800 обучающих картинок)", "log"),
          ("val_loss", "loss на val\n(кросс-энтропия, 1200 отложенных картинок)", "log"),
          ("auroc", "AUROC на val\n(среднее по 300 классам, один против всех)", "lin"),
          ("acc", "точность на val (300 классов,\nслучайное угадывание 0.003)", "lin")]
rows = [("innate", "сеть с телом только из G\n(«врождённая»)"), ("trained", "p-сеть после дообучения\n(19 шагов по 128 картинок)")]
for r, (key, rlab) in enumerate(rows):
    for c, (m, ttl, sc) in enumerate(panels):
        ax = axs[r, c]
        for i, (lab, z) in enumerate(runs):
            it = [q["iter"] for q in z["log"]]
            v = [q[key][m] for q in z["log"]]
            ax.plot(it, v, color=PAL[i], lw=2, label=lab)
            ax.text(it[-1], v[-1], " %.3f" % v[-1], color=PAL[i], fontsize=12, va="center")
        if m == "acc":
            ax.axhline(0.54, color=MUTED, ls="--", lw=1.2)
            ax.text(0, 0.545, "несжатый бэкбон, 60 эпох: 0.54", color=MUTED, fontsize=11, va="bottom")
        if r == 0:
            ax.set_title(ttl, fontsize=13)
        if c == 0:
            ax.set_ylabel(rlab, fontsize=13, color=INK)
        if r == 1:
            ax.set_xlabel("итерация внешнего цикла")
        if sc == "log":
            ax.set_yscale("log")
        ax.grid(True, color=GRID)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=len(runs), fontsize=13, frameon=False)
fig.suptitle("Omniglot, 300 фоновых символов, сеть 784-64-32-300: тело (52 320 весов) сжато через G с синусоидальной кодировкой", fontsize=16, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(out, dpi=90)
print("saved", out)
