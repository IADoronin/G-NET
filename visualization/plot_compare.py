import sys
import json
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv, _a = sys.argv[:1], sys.argv[1:]
src, out, ref = _a[0], _a[1], _a[2]
sub = _a[3] if len(_a) > 3 else None
r = json.load(open(src))
npos, E, C = r["npos"], r["E"], r["curves"]
base = {"b0": "без регуляризации", "l2:30": "L2 λ=30", "l2:100": "L2 λ=100", "l2:300": "L2 λ=300", "b3head": "бэкбон", "gbhead:runs/gbo_sin_h30_body.pt": "G 21× заморожена, учится голова", "gbfull:runs/gbo_sin_h30_body.pt": "старт из G 21×, учится всё", "gbz:runs/gbo_sin_h30_body.pt": "учится только G 21× + голова", "b3full": "старт из бэкбона, учится всё", 
        "proj:runs/j3_d32_F.pt": "старая F", "proj:runs/j4_d32_F.pt": "новая F (слепая к масштабу)", "proj:runs/j4p_d32_F.pt": "новая F (PCA-зонды)", "proj1:runs/j4p_d32_F.pt": "новая F (PCA), проекция 1 раз", "proj:runs/j6_d32_F.pt": "мета-F (все сети проецируются)", "proj:runs/j4_d32_F.pt": "новая F (случайные зонды)"}


def label(m):
    p = m.split("+")
    s = base.get(p[0], p[0])
    for q in p[1:]:
        s += " + аугм." if q == "aug" else " + dropout %s" % q[4:]
    return s


PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
ms = list(C.keys())
fig = plt.figure(figsize=(20, 15))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.42, wspace=0.18, left=0.27, right=0.98, top=0.92, bottom=0.06)
axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
axs[0].set_position([0.06, 0.53, 0.42, 0.37])
axs[1].set_position([0.56, 0.53, 0.42, 0.37])
ax = axs[0]
rows = []
R = torch.tensor(C[ref]["val_auc"][-1])
for i, m in enumerate(ms):
    c = C[m]
    v = torch.tensor(c["val_auc"])
    mu = v.mean(1)
    ax.plot(c["step"], mu, color=PAL[i % 8], lw=2.2, label=label(m))
    fin = v[-1]
    dlt = fin - R
    rows.append((m, float(fin.mean()), float(1.96 * fin.std() / E ** 0.5), float(mu.max()), int(c["step"][int(mu.argmax())]),
                 float(torch.tensor(c["train_auc"][-1]).mean()), float(torch.tensor(c["train_bce"][-1]).mean()), float(torch.tensor(c["val_bce"][-1]).mean()),
                 float(dlt.mean()), float(1.96 * dlt.std() / E ** 0.5), float((dlt > 0).float().mean())))
lo = min(float(torch.tensor(C[m]["val_auc"]).mean(1)[2:].min()) for m in ms)
ax.set_ylim(max(lo - 0.01, 0.84), None)
ax.set_xlabel("шаг обучения")
ax.set_ylabel("val AUROC (среднее по %d эпизодам)" % E)
ax.set_title("val AUROC по ходу обучения", fontsize=15)
ax.grid(True, color=GRID)
ax.legend(fontsize=12, loc="lower right", frameon=True, framealpha=0.9)
ax = axs[1]
RA = torch.tensor(C[ref]["val_auc"])
for i, m in enumerate(ms):
    if m == ref:
        continue
    D = torch.tensor(C[m]["val_auc"]) - RA
    if abs(float(D[-1].mean())) > 0.03:
        continue
    mu = D.mean(1)
    ci = 1.96 * D.std(1) / E ** 0.5
    st = C[m]["step"]
    ax.fill_between(st[1:], (mu - ci)[1:], (mu + ci)[1:], color=PAL[i % 8], alpha=0.15, linewidth=0)
    ax.plot(st[1:], mu[1:], color=PAL[i % 8], lw=2.2)
ax.axhline(0, color=MUTED, lw=1.2, ls="--")
ax.set_ylim(-0.02, 0.02)
ax.set_xlabel("шаг обучения")
ax.set_ylabel("разница val AUROC (ось обрезана до ±0.02)")
ax.set_title("Разница с «%s» по ходу обучения\n(методы в пределах ±0.03; полоса - 95%%)" % label(ref), fontsize=14)
ax.grid(True, color=GRID)
ax = axs[2]
for i, row in enumerate(rows):
    y = len(rows) - 1 - i
    ax.errorbar(row[8], y, xerr=row[9], fmt="o", color=PAL[i % 8], ms=9, lw=2.2, capsize=5)
ax.axvline(0, color=MUTED, lw=1.2, ls="--")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(["%s  [%.3f]" % (label(r[0]), r[1]) for r in rows][::-1], fontsize=12)
ax.set_xlabel("разница val AUROC с «%s»" % label(ref))
ax.set_title("Разница в конце (шаг 600), парная по эпизодам\nточка - среднее, усы - 95%; [ ] - val AUROC в конце", fontsize=14)
ax.grid(True, axis="x", color=GRID)
for a in axs:
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)
word = "картинки" if npos % 10 in (2, 3, 4) and npos not in (12, 13, 14) else "картинок"
fig.suptitle("%d %s символа; %s; по 4 сети на эпизод" % (npos, word, sub or "%d тестовых эпизодов (40 незнакомых символов × 2)" % E), fontsize=16, fontweight="bold")
fig.savefig(out, dpi=90)
print("| метод | val AUROC в конце | max val AUROC (шаг) | train AUROC | train BCE | val BCE | разница с %s | доля эпизодов, где лучше |" % label(ref))
print("|---|---|---|---|---|---|---|---|")
for row in rows:
    print("| %s | %.4f ± %.4f | %.4f (%d) | %.4f | %.4f | %.3f | %+.4f ± %.4f | %.0f%% |" % (label(row[0]), row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9], 100 * row[10]))
