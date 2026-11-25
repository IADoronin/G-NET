import argparse
import csv
import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["full", "g", "gshared", "cp", "tucker", "hashed", "narrow"]
LABEL = {"full": "полная сеть", "g": "G, своя g-сеть на слой", "gshared": "G, одна g-сеть на все слои", "cp": "CP-разложение",
         "tucker": "Tucker-2", "hashed": "HashedNets", "narrow": "узкая сеть"}
COLOR = {"full": "#0b0b0b", "g": "#2a78d6", "gshared": "#6250d6", "cp": "#eb6834", "tucker": "#eda100", "hashed": "#1baf7a", "narrow": "#e87ba4"}
GRID, MUTED = "#e6e5e1", "#52514e"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def load(out, prefix):
    res = []
    for d in sorted(os.listdir(out)):
        p = os.path.join(out, d, "result.json")
        if d.startswith(prefix) and os.path.exists(p):
            r = json.load(open(p))
            if not r.get("diverged") and r.get("final"):
                res.append(r)
    return res


def ms(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return float("nan"), float("nan")
    m = sum(v) / len(v)
    s = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
    return m, s


def erank(r):
    ks = r.get("kernel_stats") or []
    return ms([k["eff_rank"] / k["max_rank"] for k in ks if k["max_rank"] > 1])[0]


def corr(r):
    ks = r.get("kernel_stats") or []
    return ms([k["mean_abs_corr"] for k in ks])[0]


def group(rs, key):
    g = {}
    for r in rs:
        g.setdefault(key(r), []).append(r)
    return g


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def pareto_report(out, dataset, adir):
    rs = load(out, "pareto_%s_" % dataset)
    if not rs:
        print("no pareto results yet")
        return
    g = group(rs, lambda r: (r["cfg"]["meta"]["method"], r["cfg"]["meta"]["frac"]))
    rows = []
    for (m, f), lst in sorted(g.items(), key=lambda kv: (ORDER.index(kv[0][0]), -kv[0][1])):
        acc = ms([r["final"]["eval_acc"] for r in lst])
        rows.append([m, "1/%d" % round(1 / f), len(lst), round(ms([r["body_params"] for r in lst])[0]), "%.4f" % acc[0], "%.4f" % acc[1],
                     "%.4f" % ms([r["final"]["eval_auroc"] for r in lst])[0], "%.4f" % ms([r["final"]["eval_loss"] for r in lst])[0],
                     "%.3f" % ms([erank(r) for r in lst])[0], "%.3f" % ms([corr(r) for r in lst])[0], "%.0f" % ms([r["time"] for r in lst])[0]])
    hdr = ["method", "budget", "seeds", "body_params", "test_acc_mean", "test_acc_std", "test_auroc", "test_loss", "eff_rank_frac", "mean_abs_corr", "time_s"]
    write_csv(os.path.join(adir, "pareto_%s.csv" % dataset), hdr, rows)
    print("\n".join(" | ".join(str(x) for x in r) for r in [hdr] + rows))
    fig, axs = plt.subplots(1, 3, figsize=(21, 6.4))
    for m in ORDER:
        pts = sorted([(ms([r["body_params"] for r in lst])[0], lst) for (mm, f), lst in g.items() if mm == m], key=lambda t: t[0])
        if not pts:
            continue
        x = [p for p, _ in pts]
        for ax, key in zip(axs, ["eval_acc", "eval_loss", "eval_auroc"]):
            y = [ms([r["final"][key] for r in lst]) for _, lst in pts]
            ax.errorbar(x, [a for a, _ in y], yerr=[s for _, s in y], color=COLOR[m], lw=2.2, marker="*" if m == "full" else "o", ms=12 if m == "full" else 6,
                        capsize=4, label=LABEL[m])
    titles = ["точность на тесте", "loss на тесте", "AUROC на тесте (по классам)"]
    for ax, t in zip(axs, titles):
        ax.set_xscale("log")
        ax.set_xlabel("число параметров тела сети (логарифмическая шкала)")
        ax.set_title(t)
        ax.grid(True, color=GRID)
    axs[0].legend(fontsize=11, loc="lower right")
    fig.suptitle("%s: качество против размера при сжатии разными способами; точка - среднее по зёрнам, усы - разброс (ст. отклонение)" % dataset.upper(), fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(adir, "pareto_%s.png" % dataset), dpi=100)
    plt.close()
    fracs = sorted({f for (_, f) in g if f < 1})
    for f in fracs:
        fig, axs = plt.subplots(1, 4, figsize=(24, 6.2))
        for m in ORDER:
            lst = g.get((m, 1.0 if m == "full" else f))
            if not lst:
                continue
            ne = min(len(r["curve"]) for r in lst)
            ep = [r["curve"][i]["epoch"] for i in range(ne) for r in lst[:1]]
            for ax, key in zip(axs, ["train_loss", "eval_loss", "eval_acc", "eval_auroc"]):
                y = [ms([r["curve"][i][key] for r in lst])[0] for i in range(ne)]
                ax.plot(ep, y, color=COLOR[m], lw=2, label="%s (%d тыс.)" % (LABEL[m], round(ms([r["body_params"] for r in lst])[0] / 1000)))
        for ax, t, lg in zip(axs, ["loss на обучении", "loss на тесте", "точность на тесте", "AUROC на тесте"], [True, True, False, False]):
            ax.set_title(t)
            ax.set_xlabel("эпоха")
            ax.grid(True, color=GRID)
            if lg:
                ax.set_yscale("log")
        axs[0].legend(fontsize=10)
        fig.suptitle("%s, бюджет 1/%d от полной сети: кривые обучения (среднее по зёрнам)" % (dataset.upper(), round(1 / f)), fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(adir, "curves_%s_f%d.png" % (dataset, round(1 / f))), dpi=90)
        plt.close()


def ablation_report(out, dataset, adir):
    rs = load(out, "abl_%s_" % dataset) + [r for r in load(out, "pareto_%s_g_" % dataset)]
    rs = [r for r in rs if r["cfg"]["meta"].get("frac") == 1 / 16 or "abl_" in r["name"]]
    if not rs:
        print("no ablation results yet")
        return
    key = lambda r: (r["cfg"]["spec"].get("enc", "sin"), r["cfg"]["spec"].get("act", "sin"), r["cfg"]["spec"].get("w0", 10.0))
    rows = []
    for k, lst in sorted(group(rs, key).items()):
        acc = ms([r["final"]["eval_acc"] for r in lst])
        rows.append([k[0], k[1], k[2], len(lst), round(ms([r["body_params"] for r in lst])[0]), "%.4f" % acc[0], "%.4f" % acc[1],
                     "%.3f" % ms([erank(r) for r in lst])[0], "%.3f" % ms([corr(r) for r in lst])[0]])
    hdr = ["encoding", "activation", "w0", "seeds", "body_params", "test_acc_mean", "test_acc_std", "eff_rank_frac", "mean_abs_corr"]
    write_csv(os.path.join(adir, "ablation_%s.csv" % dataset), hdr, rows)
    print("\n".join(" | ".join(str(x) for x in r) for r in [hdr] + rows))


def tune_report(out, dataset, adir):
    rs = load(out, "tune_%s_" % dataset)
    if not rs:
        print("no tuning results yet")
        return
    rows = [[r["cfg"]["meta"]["method"], r["cfg"]["opt"], r["cfg"]["lr"], r["body_params"], "%.4f" % r["final"]["eval_acc"]] for r in rs]
    rows.sort(key=lambda x: (ORDER.index(x[0]), -float(x[4])))
    write_csv(os.path.join(adir, "tune_%s.csv" % dataset), ["method", "opt", "lr", "body_params", "val_acc"], rows)
    print("\n".join(" | ".join(str(x) for x in r) for r in rows))


def local_report(out, adir):
    rs = load(out, "local_")
    rows = []
    for r in rs:
        s = r["cfg"]["spec"]
        rows.append([r["name"], r["body_params"], "%.4f" % r["final"]["eval_acc"], "%.4f" % r["final"]["eval_loss"], "%.4f" % r["final"]["eval_auroc"],
                     "%.3f" % erank(r), "%.3f" % corr(r)])
    write_csv(os.path.join(adir, "local.csv"), ["run", "body_params", "test_acc", "test_loss", "test_auroc", "eff_rank_frac", "mean_abs_corr"], rows)
    print("\n".join(" | ".join(str(x) for x in r) for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--what", default="tune,pareto,ablation")
    a = ap.parse_args()
    adir = os.path.join(a.out, "analysis")
    os.makedirs(adir, exist_ok=True)
    for w in a.what.split(","):
        print("==== %s" % w)
        {"tune": tune_report, "pareto": pareto_report, "ablation": ablation_report}.get(w, lambda o, d, ad: local_report(o, ad))(a.out, a.dataset, adir)
    print("saved to %s" % adir)


if __name__ == "__main__":
    main()
