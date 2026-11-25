import sys
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
RUNS = [("runs/m_conv64_964_curve.json", "обычная, 64 канала (112 тыс. весов)"),
        ("runs/g64_30_20_siren_curve.json", "G-16× SIREN (7.0 тыс.)"),
        ("runs/m_conv16_964_curve.json", "обычная, 16 каналов (7.2 тыс.)"),
        ("runs/g64_10_10_siren_curve.json", "G-48× SIREN (2.3 тыс.)"),
        ("runs/m_conv8_964_curve.json", "обычная, 8 каналов (1.9 тыс.)"),
        ("runs/g64_30_20_relu_curve_partial.json", "G-16× ReLU (7.0 тыс., остановлена)")]
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#52514e"]
MUTED, GRID = "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axs = plt.subplots(1, 4, figsize=(24, 6.2))
for i, (f, lab) in enumerate(RUNS):
    if not os.path.exists(f):
        continue
    c = json.load(open(f))
    ls = "--" if "ReLU" in lab else "-"
    axs[0].plot(c["epoch"], c["train_loss"], color=PAL[i], lw=2.2, ls=ls, label=lab)
    axs[1].plot(c["epoch"], c["val_loss"], color=PAL[i], lw=2.2, ls=ls)
    axs[2].plot(c["epoch"], c["val_acc"], color=PAL[i], lw=2.2, ls=ls)
    axs[3].plot(c["fs_epoch"], c["fs_val_auroc"], color=PAL[i], lw=2.2, ls=ls, marker="o", ms=4)
titles = ["loss на обучении\n(964 фоновых символа, 16 картинок на символ)", "loss на проверке\n(те же символы, 4 отложенные картинки)",
          "точность на проверке\n(964 класса)", "AUROC на новых символах (валидация)\nпрототип по 2 картинкам, 18 своих против 1000 чужих"]
for ax, t in zip(axs, titles):
    ax.set_title(t, fontsize=14)
    ax.set_xlabel("эпоха", fontsize=13)
    ax.grid(True, color=GRID)
axs[0].set_yscale("log")
axs[1].set_yscale("log")
axs[3].set_ylim(0.9, 1.0)
axs[0].legend(fontsize=11, loc="lower left", frameon=True, framealpha=0.9)
fig.suptitle("Предобучение: G (веса свёрток порождают g-сети по позиционному коду) против обычных свёрточных сетей того же и большего размера; в скобках - число параметров тела",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(out, dpi=90)
print("saved", out)
