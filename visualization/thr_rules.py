import json, sys, math
R = json.load(open(sys.argv[1]))


def pr(r, t):
    tp = sum(v >= t for v in r["s_pos"]); fp = sum(v >= t for v in r["s_neg_all"])
    return (tp / (tp + fp) if tp + fp else 0.0), tp / len(r["s_pos"])


def evaluate(rule):
    ok, P, Rr = 0, 0, 0
    for r in R:
        p, rc = pr(r, rule(r))
        ok += p >= 0.75 and rc >= 0.75; P += p; Rr += rc
    return ok, P / len(R), Rr / len(R)


def cal_q(r, k):
    return r["cal_top"][k]


def gap_rule(lo_k, hi_k, minfrac):
    def rule(r):
        s = sorted(r["s_pos"] + r["s_neg_all"], reverse=True)
        lo = cal_q(r, lo_k)
        best, bt = -1, None
        for i in range(1, 80):
            if s[i] < lo:
                break
            g = s[i - 1] - s[i]
            if g > best:
                best, bt = g, (s[i - 1] + s[i]) / 2
        return bt if bt is not None else cal_q(r, hi_k)
    return rule


def loo_q(frac, delta):
    def rule(r):
        l = sorted(r["loo"])
        return l[int(frac * (len(l) - 1))] + delta
    return rule


rules = {}
n_cal = R[0]["n_cal"]
for k in [3, 5, 7, 10, 15]:
    rules["cal top-%d (FP rate %.4f)" % (k, k / n_cal)] = (lambda kk: lambda r: cal_q(r, kk))(k)
for frac in [0.0, 0.02, 0.05, 0.1]:
    for delta in [-0.02, 0.0, 0.02]:
        rules["loo %.0f%% quantile %+.2f" % (100 * frac, delta)] = loo_q(frac, delta)
for frac in [0.02, 0.05]:
    for k in [3, 5, 10]:
        rules["max(loo %.0f%%, cal top-%d)" % (100 * frac, k)] = (lambda f_, kk: lambda r: max(loo_q(f_, 0.0)(r), cal_q(r, kk)))(frac, k)
        rules["mean(loo %.0f%%, cal top-%d)" % (100 * frac, k)] = (lambda f_, kk: lambda r: 0.5 * (loo_q(f_, 0.0)(r) + cal_q(r, kk)))(frac, k)
for lo in [10, 20, 30]:
    rules["transductive: largest gap above cal top-%d" % lo] = gap_rule(lo, 5, 0)
rules["oracle"] = None
for name, rule in rules.items():
    if rule is None:
        ok = 0
        for r in R:
            best = max(min(*pr(r, t)) for t in r["s_pos"])
            ok += best >= 0.75
        print("%-50s episodes both>=0.75: %d of %d" % (name, ok, len(R)))
        continue
    ok, P, Rr = evaluate(rule)
    print("%-50s episodes both>=0.75: %2d of %d | mean P %.3f R %.3f" % (name, ok, len(R), P, Rr))


def excess_rule(lo_k=30, shrink=1.0):
    def rule(r):
        pile = sorted(r["s_pos"] + r["s_neg_all"], reverse=True)
        cal = r["cal_top"]; n_cal = r["n_cal"]; N = len(pile)
        def fp_est(t):
            return N * sum(v >= t for v in cal) / n_cal
        def cnt(t):
            return sum(v >= t for v in pile)
        t0 = cal[lo_k]
        npos = max(1.0, cnt(t0) - fp_est(t0))
        best, bt = -1, t0
        for i in range(0, 80):
            t = pile[i]
            if t < t0:
                break
            c = cnt(t); tp = max(0.0, c - shrink * fp_est(t))
            m = min(tp / c, tp / npos)
            if m > best:
                best, bt = m, t
        return bt
    return rule


print("--- transductive excess-over-negatives rule")
for lo in [20, 30, 50]:
    for sh in [1.0, 1.5]:
        ok, P, Rr = evaluate(excess_rule(lo, sh))
        print("%-50s episodes both>=0.75: %2d of %d | mean P %.3f R %.3f" % ("excess, t0=cal top-%d, FP x%.1f" % (lo, sh), ok, len(R), P, Rr))

import statistics as st


def z_rule(src, zt):
    def rule(r):
        if src == "pile":
            v = r["s_pos"] + r["s_neg_all"]
        else:
            v = r["s_neg_all"] if src == "negs_oracle" else None
        med = st.median(v); mad = st.median([abs(a - med) for a in v]) * 1.4826
        return med + zt * mad
    return rule


print("--- z-score thresholds (median and MAD of the unlabeled test pile)")
for zt in [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]:
    ok, P, Rr = evaluate(z_rule("pile", zt))
    print("%-50s episodes both>=0.75: %2d of %d | mean P %.3f R %.3f" % ("pile median + %.1f MAD" % zt, ok, len(R), P, Rr))
