import json
import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [("обычная, 64 канала\n112 тыс.", "runs/ftt_m_conv64.json", "lr:1e-4", None),
        ("G-16×\n7.0 тыс.", "runs/ftt_g30_full.json", "gbfull", ("runs/ftt_g30_gb.json", "gblr:1e-4")),
        ("обычная, 16 каналов\n7.2 тыс.", "runs/ftt_m_conv16.json", "lr:1e-4", None),
        ("G-48×\n2.3 тыс.", "runs/ftt_g10_full.json", "gbfull", ("runs/ftt_g10_gb.json", "gblr:1e-3")),
        ("обычная, 8 каналов\n1.9 тыс.", "runs/ftt_m_conv8.json", "lr:1e-4", None)]


def pr(f, k=5):
    t = f["cal_top"][k]
    tp = sum(v >= t for v in f["s_pos"])
    fp = sum(v >= t for v in f["s_neg_all"])
    return (tp / (tp + fp) if tp + fp else 0.0), tp / len(f["s_pos"])


def stats(curves, finals, key):
    ap = torch.tensor(curves["val_ap"])
    au = torch.tensor(curves["val_auc"])
    i = 0 if key == "step0" else -1
    fs = [f["step0"] if key == "step0" else f for f in finals]
    both = sum(1 for f in fs if min(*pr(f)) >= 0.75)
    P = sum(pr(f)[0] for f in fs) / len(fs)
    R = sum(pr(f)[1] for f in fs) / len(fs)
    return float(au[i].mean()), float(ap[i].mean()), float(ap[i].std() / ap.shape[1] ** 0.5), both, P, R, len(fs)


rows = []
for name, path, m, alt in RUNS:
    if not os.path.exists(path):
        continue
    r = json.load(open(path))
    c, f = r["curves"][m], r["final"][m]
    rows.append((name, "прототип (без дообучения)", stats(c, f, "step0")))
    if alt and os.path.exists(alt[0]):
        r2 = json.load(open(alt[0]))
        rows.append((name, "только параметры g-сетей", stats(r2["curves"][alt[1]], r2["final"][alt[1]], "end")))
    rows.append((name, "все веса, без штрафа", stats(c, f, "end")))
for n, k, s in rows:
    print("%-28s %-28s AUROC %.4f | AP %.3f ± %.3f | both>=0.75 %d of %d | mean P %.2f R %.2f" % (n.replace("\n", " "), k, s[0], s[1], s[2], s[3], s[6], s[4], s[5]))
json.dump([(n, k, s) for n, k, s in rows], open("runs/ftt_summary.json", "w"))

PAL = {"прототип (без дообучения)": "#52514e", "только параметры g-сетей": "#eb6834", "все веса, без штрафа": "#2a78d6"}
MUTED, GRID = "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axs = plt.subplots(1, 2, figsize=(20, 7))
nets = []
for n, _, _ in rows:
    if n not in nets:
        nets.append(n)
kinds = list(PAL)
w = 0.27
for ax, idx, title in [(axs[0], 1, "средняя точность (AP) на тесте\n18 своих картинок против 1000 чужих; усы - ±1 ст. ошибка по 80 эпизодам"),
                       (axs[1], 3, "эпизодов, где precision и recall ≥ 0.75 (из 80)\nпорог - 5-я по величине оценка на калибровочном пуле чужих")]:
    for j, k in enumerate(kinds):
        xs, ys, es = [], [], []
        for i, n in enumerate(nets):
            for n2, k2, s in rows:
                if n2 == n and k2 == k:
                    xs.append(i + (j - 1) * w)
                    ys.append(s[idx])
                    es.append(s[2] if idx == 1 else 0)
        ax.bar(xs, ys, width=w * 0.92, color=PAL[k], label=k, yerr=es if idx == 1 else None, capsize=4)
        for x_, y_, e_ in zip(xs, ys, es):
            ax.text(x_, y_ + (e_ + 0.006 if idx == 1 else 0.8), ("%.2f" % y_) if idx == 1 else str(y_), ha="center", va="bottom", fontsize=11)
    ax.set_xticks(range(len(nets)))
    ax.set_xticklabels(nets, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, axis="y", color=GRID)
    ax.set_axisbelow(True)
axs[0].set_ylim(0.4, 0.98)
axs[0].legend(fontsize=12, loc="lower left", frameon=True, framealpha=0.95)
fig.suptitle("Дообучение на новом символе по 2 картинкам, ТЕСТ: 40 символов × 2 эпизода; сети обучены одинаково (964 фоновых символа, 60 эпох), 150 шагов дообучения",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("fig_ft_test.png", dpi=90)
print("saved fig_ft_test.png")
