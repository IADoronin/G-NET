import sys
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

gn = sys.argv[1]
out = sys.argv[2]
COL = {"gray": "#2a78d6", "sin": "#eb6834"}
NAME = {"gray": "код Грея (Шуваев)", "sin": "синусы (позиционная кодировка)"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
runs = {}
for enc in ["gray", "sin"]:
    p = "runs/gb_%s_gn%s.json" % (enc, gn)
    if os.path.exists(p):
        runs[enc] = json.load(open(p))
if not runs:
    raise SystemExit("no data")
fig, axs = plt.subplots(2, 4, figsize=(22, 10))
panels = [("train_loss", "loss на train (кросс-энтропия, 10 000 обучающих картинок)", False),
          ("val_loss", "loss на val (кросс-энтропия, 10 000 тестовых картинок)", False),
          ("auroc", "AUROC на val (среднее по 10 классам, один против всех)", True),
          ("acc", "точность на val", True)]
for r, (key, title) in enumerate([("innate", "сеть, собранная только из g-сетей (врождённая)"), ("trained", "p-сеть после дообучения 1/6 эпохи")]):
    for c, (m, ttl, up) in enumerate(panels):
        ax = axs[r, c]
        for enc, z in runs.items():
            it = [q["iter"] for q in z["log"]]
            v = [q[key][m] for q in z["log"]]
            ax.plot(it, v, color=COL[enc], lw=2, label="%s, %d параметров" % (NAME[enc], z["g_params"]))
            ax.text(it[-1], v[-1], " %.3f" % v[-1], color=COL[enc], fontsize=12, va="center")
        if r == 0:
            ax.set_title(ttl, fontsize=13)
        if c == 0:
            ax.set_ylabel(title, fontsize=13, color=INK)
        if r == 1:
            ax.set_xlabel("итерация внешнего цикла")
        if up:
            lo = min(min(q[key][m] for q in z["log"][5:]) for z in runs.values()) if all(len(z["log"]) > 6 for z in runs.values()) else None
            if lo is not None:
                ax.set_ylim(max(lo - 0.02, 0), 1.0)
        else:
            ax.set_yscale("log")
        ax.grid(True, color=GRID)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, fontsize=13, frameon=False)
n_it = max(len(z["log"]) for z in runs.values())
pp = list(runs.values())[0]["p_params"]
fig.suptitle("MNIST 784-800-10 (%d параметров), геномное бутылочное горлышко GN%s: сжатие ~%.0f×, %d из 500 итераций" % (pp, gn, pp / list(runs.values())[0]["g_params"], n_it), fontsize=16, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(out, dpi=90)
print("saved", out)
