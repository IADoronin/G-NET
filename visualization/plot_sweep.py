import sys
import json
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

z = json.load(open(sys.argv[1]))
out = sys.argv[2]
title = sys.argv[3] if len(sys.argv) > 3 else ""
C = z["curves"]
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]


def p_of(m):
    for q in m.split("+")[1:]:
        if q.startswith("drop"):
            return float(q[4:])
    return 0.0


rows = [("без аугментации", [m for m in C if "aug" not in m.split("+")[1:]]), ("с аугментацией", [m for m in C if "aug" in m.split("+")[1:]])]
rows = [r for r in rows if r[1]]
plt.rcParams.update({"font.size": 14})
fig, axs = plt.subplots(len(rows), 2, figsize=(15, 5.2 * len(rows)), squeeze=False)
for r, (lab, ms) in enumerate(rows):
    ms = sorted(ms, key=p_of)
    for i, m in enumerate(ms):
        c = C[m]
        st = c["step"]
        col = RAMP[{0.0: 0, 0.1: 1, 0.3: 2, 0.5: 3, 0.7: 4}.get(round(p_of(m), 1), 2)]
        va = torch.tensor(c["val_auc"]).mean(1)
        trb = torch.tensor(c["train_bce"]).mean(1)
        vab = torch.tensor(c["val_bce"]).mean(1)
        p = p_of(m)
        axs[r, 0].plot(st, va, color=col, lw=2, label="dropout p=%.1f: в конце %.3f, макс %.3f (шаг %d)" % (p, va[-1], va.max(), st[int(va.argmax())]))
        axs[r, 1].plot(st, vab, color=col, lw=2, label="p=%.1f: val %.2f" % (p, vab[-1]))
        axs[r, 1].plot(st, trb, color=col, lw=2, ls="--")
    axs[r, 0].set_title("val AUROC, %s" % lab, fontsize=15)
    axs[r, 0].set_xlabel("шаг обучения")
    axs[r, 0].set_ylabel("AUROC на отложенных картинках")
    axs[r, 0].grid(alpha=0.25)
    axs[r, 0].legend(fontsize=11.5, loc="lower right")
    lo = min(float(torch.tensor(C[m]["val_auc"]).mean(1)[3:].min()) for m in ms)
    axs[r, 0].set_ylim(lo - 0.04, None)
    axs[r, 1].set_yscale("log")
    axs[r, 1].set_title("BCE, %s: сплошная - val, пунктир - train" % lab, fontsize=15)
    axs[r, 1].set_xlabel("шаг обучения")
    axs[r, 1].set_ylabel("BCE (лог. шкала)")
    axs[r, 1].grid(alpha=0.25)
    axs[r, 1].legend(fontsize=11.5, loc="lower left")
for a in axs.flat:
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)
if title:
    fig.suptitle(title, fontsize=16)
fig.tight_layout()
fig.savefig(out, dpi=110)
for m in C:
    c = C[m]
    va = torch.tensor(c["val_auc"]).mean(1)
    print("%-22s val AUROC end %.4f max %.4f@%d | train BCE %.4f val BCE %.3f" % (m, va[-1], va.max(), c["step"][int(va.argmax())], torch.tensor(c["train_bce"]).mean(1)[-1], torch.tensor(c["val_bce"]).mean(1)[-1]))
