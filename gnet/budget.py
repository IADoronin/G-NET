import math
import torch
from .nets import build, gconvs


def body_params(net):
    return sum(p.numel() for n, p in net.named_parameters() if not n.startswith("head"))


def conv_weight_count(net):
    return sum(int(torch.Size(c.p.shape if hasattr(c.p, "shape") else c.weight().shape).numel()) for c in gconvs(net))


def candidates(kind):
    if kind == "g":
        return [{"gh": gh, "gh2": max(2, int(round(2 * gh / 3)))} for gh in range(3, 161)]
    if kind == "gshared":
        return [{"gh": gh, "gh2": max(2, int(round(gh / 2)))} for gh in range(4, 513, 2)]
    if kind in ("cp", "hashed"):
        return [{"ratio": round(1.0 * 1.05 ** i, 4)} for i in range(0, 130)]
    if kind == "tucker":
        return [{"t": round(0.01 * i, 3)} for i in range(2, 101)]
    if kind == "narrow":
        return [{"width": w} for w in range(1, 65)]
    raise ValueError(kind)


_cache = {}


def count(arch, spec, ncls, in_ch):
    key = (arch, tuple(sorted(spec.items())), ncls, in_ch)
    if key not in _cache:
        torch.manual_seed(0)
        _cache[key] = body_params(build(arch, spec, ncls, in_ch))
    return _cache[key]


def match(arch, spec, target, ncls, in_ch):
    best, bp = None, None
    for c in candidates(spec["kind"]):
        s = dict(spec)
        s.update(c)
        p = count(arch, s, ncls, in_ch)
        if best is None or abs(math.log(p / target)) < abs(math.log(bp / target)):
            best, bp = s, p
    return best, bp
