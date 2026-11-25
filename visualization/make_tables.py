import json, sys, torch
base = {"b0": "без регуляризации", "l2:30": "L2 λ=30", "b3head": "бэкбон", "gbhead:runs/gbo_sin_h30_body.pt": "G 21× заморожена, учится голова", "gbfull:runs/gbo_sin_h30_body.pt": "старт из G 21×, учится всё", "gbz:runs/gbo_sin_h30_body.pt": "учится только G 21× + голова", "b3full": "старт из бэкбона, учится всё", 
        "proj:runs/j4p_d32_F.pt": "F, PCA-зонды, проекция каждый шаг", "proj1:runs/j4p_d32_F.pt": "F, PCA-зонды, проекция один раз",
        "proj:runs/j6_d32_F.pt": "мета-F (проецируются все сети)", "proj:runs/j4_d32_F.pt": "F, случайные зонды"}


def label(m):
    p = m.split("+")
    s = base.get(p[0], p[0])
    for q in p[1:]:
        s += " + аугментация" if q == "aug" else " + dropout %s" % q[4:]
    return s


def table(path, ref="b0+aug"):
    r = json.load(open(path))
    C, E = r["curves"], r["E"]
    R = torch.tensor(C[ref]["val_auc"][-1])
    out = ["| группа | val AUROC в конце | максимум val AUROC (шаг) | train BCE | val BCE | разница с «аугментацией» | эпизодов, где лучше |", "|---|---|---|---|---|---|---|"]
    for m in C:
        c = C[m]
        v = torch.tensor(c["val_auc"])
        mu = v.mean(1)
        fin = v[-1]
        d = fin - R
        ds = "-" if m == ref else "%+.4f ± %.4f" % (d.mean(), 1.96 * d.std() / E ** 0.5)
        fr = "-" if m == ref else "%.0f%%" % (100 * float((d > 0).float().mean()))
        out.append("| %s | %.4f | %.4f (%d) | %.4f | %.3f | %s | %s |" % (label(m), fin.mean(), mu.max(), c["step"][int(mu.argmax())], torch.tensor(c["train_bce"][-1]).mean(), torch.tensor(c["val_bce"][-1]).mean(), ds, fr))
    return "\n".join(out)


if __name__ == "__main__":
    s = open("doc_night.md").read()
    s = s.replace("TABLE_N2", table("runs/c4_test_n2_all.json")).replace("TABLE_N16", table("runs/c4_test_n16_all.json"))
    open("doc_night_filled.md", "w").write(s)
    print(table("runs/c4_test_n2_all.json"))
    print(table("runs/c4_test_n16_all.json"))
