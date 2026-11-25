import os
import json
from .budget import match, count

METHODS = {
    "narrow": {"kind": "narrow"},
    "g": {"kind": "g", "enc": "sin", "act": "sin"},
    "gshared": {"kind": "gshared", "enc": "sin", "act": "sin"},
    "cp": {"kind": "cp"},
    "tucker": {"kind": "tucker"},
    "hashed": {"kind": "hashed"},
}
OPTS = [("sgd", 0.05), ("sgd", 0.1), ("sgd", 0.2), ("adam", 1e-3), ("adam", 3e-3)]
NCLS = {"cifar10": 10, "cifar100": 100, "fmnist": 10, "mnist": 10, "fake": 10}
INCH = {"cifar10": 3, "cifar100": 3, "fmnist": 1, "mnist": 1, "fake": 3}


def full_params(dataset, arch):
    return count(arch, {"kind": "plain"}, NCLS[dataset], INCH[dataset])


def spec_for(dataset, arch, method, frac, base=None):
    if method == "full":
        return {"kind": "plain"}
    s, _ = match(arch, dict(base or METHODS[method]), full_params(dataset, arch) * frac, NCLS[dataset], INCH[dataset])
    return s


def cfg(name, dataset, arch, spec, opt, lr, epochs, seed, val, meta, batch=128):
    return {"name": name, "dataset": dataset, "arch": arch, "spec": spec, "opt": opt, "lr": lr, "epochs": epochs,
            "seed": seed, "val": val, "batch": batch, "meta": meta}


def tune(dataset="cifar10", arch="resnet20", frac=1 / 16, epochs=20):
    runs = []
    for m in ["full"] + list(METHODS):
        spec = spec_for(dataset, arch, m, frac)
        for opt, lr in OPTS:
            runs.append(cfg("tune_%s_%s_%s_%g" % (dataset, m, opt, lr), dataset, arch, spec, opt, lr, epochs, 0, True,
                            {"group": "tune", "method": m, "frac": 1.0 if m == "full" else frac}))
    return runs


def best_opts(out, dataset):
    best = {}
    for m in ["full"] + list(METHODS):
        top = None
        for opt, lr in OPTS:
            p = os.path.join(out, "tune_%s_%s_%s_%g" % (dataset, m, opt, lr), "result.json")
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            if r.get("diverged") or not r.get("final"):
                continue
            acc = r["final"]["eval_acc"]
            if top is None or acc > top[0]:
                top = (acc, opt, lr)
        best[m] = (top[1], top[2]) if top else ("sgd", 0.1)
        if top is None:
            print("WARNING: no tuning results for %s on %s, using SGD 0.1 - run tune_%s first" % (m, dataset, dataset), flush=True)
    return best


def pareto(out, dataset="cifar10", arch="resnet20", fracs=(1 / 4, 1 / 8, 1 / 16, 1 / 32), seeds=(0, 1, 2), epochs=60):
    best = best_opts(out, dataset)
    runs = []
    for seed in seeds:
        o, lr = best["full"]
        runs.append(cfg("pareto_%s_full_s%d" % (dataset, seed), dataset, arch, {"kind": "plain"}, o, lr, epochs, seed, False,
                        {"group": "pareto", "method": "full", "frac": 1.0}))
        for frac in fracs:
            for m in METHODS:
                o, lr = best[m]
                runs.append(cfg("pareto_%s_%s_f%d_s%d" % (dataset, m, round(1 / frac), seed), dataset, arch,
                                spec_for(dataset, arch, m, frac), o, lr, epochs, seed, False, {"group": "pareto", "method": m, "frac": frac}))
    return runs


ABL = [("sin", "sin", 10.0), ("sin", "relu", 10.0), ("gray", "sin", 10.0), ("gray", "relu", 10.0), ("rff", "sin", 10.0),
       ("rff", "relu", 10.0), ("learned", "sin", 10.0), ("learned", "relu", 10.0), ("sin", "sin", 3.0), ("sin", "sin", 30.0)]


def ablation(out, dataset="cifar10", arch="resnet20", frac=1 / 16, seeds=(0, 1, 2), epochs=60):
    o, lr = best_opts(out, dataset)["g"]
    runs = []
    for seed in seeds:
        for enc, act, w0 in ABL:
            if (enc, act, w0) == ("sin", "sin", 10.0):
                name = "pareto_%s_g_f%d_s%d" % (dataset, round(1 / frac), seed)
            else:
                name = "abl_%s_%s_%s_w%g_f%d_s%d" % (dataset, enc, act, w0, round(1 / frac), seed)
            spec = spec_for(dataset, arch, "g", frac, {"kind": "g", "enc": enc, "act": act, "w0": w0})
            runs.append(cfg(name, dataset, arch, spec, o, lr, epochs, seed, False,
                            {"group": "ablation", "method": "g", "enc": enc, "act": act, "w0": w0, "frac": frac}))
    return runs


def local_fmnist(out, epochs=8):
    runs = []
    for enc, act, w0 in ABL[:8]:
        spec = spec_for("fmnist", "conv4", "g", 1 / 16, {"kind": "g", "enc": enc, "act": act, "w0": w0})
        runs.append(cfg("local_fmnist_g_%s_%s" % (enc, act), "fmnist", "conv4", spec, "adam", 2e-3, epochs, 0, False,
                        {"group": "local", "method": "g", "enc": enc, "act": act, "w0": w0, "frac": 1 / 16}))
    for m in ["narrow", "cp", "tucker", "hashed", "gshared"]:
        runs.append(cfg("local_fmnist_%s" % m, "fmnist", "conv4", spec_for("fmnist", "conv4", m, 1 / 16), "adam", 2e-3, epochs, 0, False,
                        {"group": "local", "method": m, "frac": 1 / 16}))
    return runs


def smoke(out):
    runs = []
    for m in ["full"] + list(METHODS):
        runs.append(cfg("smoke_%s" % m, "fake", "resnet20", spec_for("fake", "resnet20", m, 1 / 16), "sgd", 0.05, 2, 0, False,
                        {"group": "smoke", "method": m, "frac": 1 / 16}, batch=256))
    return runs


def get(grid, out):
    table = {
        "smoke": lambda: smoke(out),
        "tune_cifar10": lambda: tune("cifar10"),
        "pareto_cifar10": lambda: pareto(out, "cifar10"),
        "ablation_cifar10": lambda: ablation(out, "cifar10"),
        "tune_cifar100": lambda: tune("cifar100"),
        "pareto_cifar100": lambda: pareto(out, "cifar100", seeds=(0, 1)),
        "local_fmnist": lambda: local_fmnist(out),
    }
    return table[grid]()
