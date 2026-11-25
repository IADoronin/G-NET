import sys
import json
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
MUTED, GRID = "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def name(arch, p):
    k = "%.1f тыс." % (p / 1000) if p < 100000 else "%d тыс." % round(p / 1000)
    if arch.startswith("conv"):
        return "обычная, %s каналов (%s)" % (arch[4:], k)
    if arch.startswith("res"):
        return "ResNet-14, ширина %s (%s)" % (arch[3:], k)
    if arch.startswith("gres"):
        a = arch[4:].split("_")
        return "G-ResNet-14, ширина %s, g-сеть %s-%s (%s)" % (a[0], a[1], a[2], k)
    if arch.startswith("sgres"):
        a = arch[5:].split("_")
        return "G-ResNet-14 (общая g-сеть), ширина %s, g-сеть %s-%s (%s)" % (a[0], a[1], a[2], k)
    if arch.startswith("u"):
        return "U-Net, %s каналов (%s)" % (arch[1:], k)
    if arch.startswith("g") and "siren" in arch:
        a = arch[1:].split("_")
        return "G, 64 канала, g-сеть %s-%s (%s)" % (a[1], a[2], k)
    if arch.startswith("g"):
        a = arch[1:].split("_")
        return "G-U-Net, %s каналов, g-сеть %s-%s (%s)" % (a[0], a[1], a[2], k)
    return arch


files = sys.argv[1].split(",")
out = sys.argv[2]
title = sys.argv[3]
kind = sys.argv[4]
if kind == "seg":
    panels = [("train_loss", "loss на обучении", True), ("val_loss", "loss на тесте", True), ("val_miou", "mIoU на тесте\n(среднее пересечение/объединение по 11 классам)", False),
              ("val_fg_auroc", "AUROC на тесте: «цифра или фон»\n(по пикселям)", False)]
else:
    panels = [("train_loss", "loss на обучении", True), ("val_loss", "loss на тесте", True), ("val_acc", "точность на тесте", False),
              ("val_auroc", "AUROC на тесте\n(среднее по 10 классам «этот против остальных»)", False)]
fig, axs = plt.subplots(1, 4, figsize=(24, 6.2))
rows = []
for i, f in enumerate(files):
    if not os.path.exists(f):
        continue
    r = json.load(open(f))
    c = r["curve"]
    lab = name(r["arch"], r["body_params"])
    cfg = r.get("config", {})
    scheduler = cfg.get("scheduler") if isinstance(cfg, dict) else None
    if scheduler == "CosineAnnealingLR":
        t_max = cfg.get("scheduler_t_max")
        if t_max is not None:
            lab += " (cosine, T_max=%s)" % t_max
    elif scheduler in ("constant", "linear_decay"):
        lab += " (%s LR)" % ("linear" if scheduler == "linear_decay" else "constant")
    elif r["arch"].startswith(("g", "sgres")):
        t_max = cfg.get("scheduler_t_max") if isinstance(cfg, dict) else None
        base = os.path.splitext(os.path.basename(f))[0]
        if t_max is None:
            match = re.search(r"_tmax(\d+)", base)
            if not match:
                match = re.search(r"_(\d+)ep$", base)
            t_max = int(match.group(1)) if match else None
        if t_max is not None:
            lab += " (T_max=%s)" % t_max
    line_style = {
        "CosineAnnealingLR": "-",
        "constant": "--",
        "linear_decay": ":",
    }.get(scheduler, "-")
    for ax, (k, t, lg) in zip(axs, panels):
        ax.plot(c["epoch"], c[k], color=PAL[i % 6], linestyle=line_style, lw=2.2, marker="o", ms=4, label=lab)
    rows.append((lab, [c[k][-1] for k, _, _ in panels]))
for ax, (k, t, lg) in zip(axs, panels):
    ax.set_title(t, fontsize=14)
    ax.set_xlabel("эпоха", fontsize=13)
    ax.grid(True, color=GRID)
    if lg:
        ax.set_yscale("log")
axs[0].legend(fontsize=11, loc="upper right", frameon=True, framealpha=0.9)
fig.suptitle(title, fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig(out, dpi=90)
for lab, v in rows:
    print("%-55s " % lab + " | ".join("%.4f" % x for x in v))
