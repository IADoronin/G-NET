import argparse
import json
import os
import subprocess
import sys
import time
import torch
import torch.nn.functional as F
from .nets import build, gconvs

SUITE = [
    ("обычная сеть", {"kind": "plain"}),
    ("G, прежняя генерация, без пересчёта", {"kind": "g", "gh": 30, "gh2": 20, "fast": False}),
    ("G, быстрая генерация, без пересчёта", {"kind": "g", "gh": 30, "gh2": 20}),
    ("G, быстрая, пересчёт генерации", {"kind": "g", "gh": 30, "gh2": 20, "ckpt": "gen"}),
    ("G, быстрая, пересчёт генерации и свёртки", {"kind": "g", "gh": 30, "gh2": 20, "ckpt": "all"}),
    ("G, быстрая, пересчёт генерации кусками по 64 канала", {"kind": "g", "gh": 30, "gh2": 20, "ckpt": "gen", "chunk": 64}),
    ("G, быстрая, пересчёт генерации кусками по 16 каналов", {"kind": "g", "gh": 30, "gh2": 20, "ckpt": "gen", "chunk": 16}),
    ("G, быстрая, пересчёт генерации и свёртки, куски по 16", {"kind": "g", "gh": 30, "gh2": 20, "ckpt": "all", "chunk": 16}),
]


def saved_bytes(net, x, y):
    params = {p.data_ptr() for p in net.parameters()}
    seen = {}

    def pack(t):
        if t.data_ptr() not in params:
            seen[(t.data_ptr(), t.numel() * t.element_size())] = 1
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = F.cross_entropy(net(x), y)
    loss.backward()
    net.zero_grad(set_to_none=True)
    return sum(k[1] for k in seen)


def exact_peak_cpu(arch, spec, batch):
    import tempfile
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True, with_stack=True) as prof:
        torch.manual_seed(0)
        net = build(arch, spec, 10, 3)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        x = torch.randn(batch, 3, 32, 32)
        y = torch.randint(0, 10, (batch,))
        for _ in range(2):
            loss = F.cross_entropy(net(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    path = os.path.join(tempfile.mkdtemp(), "mt.json")
    prof.export_memory_timeline(path, device="cpu")
    t, sizes = json.load(open(path))
    return max(sum(v) for v in sizes)


def measure(arch, spec, batch, steps, device):
    torch.manual_seed(0)
    net = build(arch, spec, 10, 3).to(device)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    n_conv = sum(c.shape[0] * c.shape[1] * c.shape[2] * c.shape[3] for c in gconvs(net))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x = torch.randn(batch, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (batch,), device=device)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    sb = saved_bytes(net, x, y)
    times = []
    for i in range(steps + 1):
        t0 = time.time()
        loss = F.cross_entropy(net(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        if i:
            times.append(time.time() - t0)
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated()
    else:
        del net, opt, x, y, loss
        peak = exact_peak_cpu(arch, spec, batch)
    return {"trainable": n_train, "conv_weights": n_conv, "saved_mb": sb / 2 ** 20, "peak_mb": peak / 2 ** 20,
            "step_s": sum(times) / len(times), "device": device, "batch": batch}


def gradcheck(arch, device):
    out = {}
    ref = None
    for mode, chunk in (("", 0), ("gen", 0), ("all", 0), ("gen", 16), ("all", 16)):
        torch.manual_seed(0)
        net = build(arch, {"kind": "g", "gh": 30, "gh2": 20, "ckpt": mode, "chunk": chunk}, 10, 3).to(device).train()
        torch.manual_seed(1)
        x = torch.randn(8, 3, 32, 32, device=device)
        y = torch.randint(0, 10, (8,), device=device)
        F.cross_entropy(net(x), y).backward()
        g = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
        if ref is None:
            ref = g
        out[(mode or "none") + ("/%d" % chunk if chunk else "")] = float((g - ref).abs().max() / ref.abs().max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--one", default="")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        print(json.dumps(gradcheck("resnet20", a.device)))
        return
    if a.one:
        print(json.dumps(measure(a.arch, json.loads(a.one), a.batch, a.steps, a.device)), flush=True)
        return
    for name, spec in SUITE:
        cmd = [sys.executable, "-m", "gnet.memtest", "--arch", a.arch, "--batch", str(a.batch), "--steps", str(a.steps),
               "--device", a.device, "--one", json.dumps(spec)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        line = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None
        res = json.loads(line) if line else {"error": "код %d: %s" % (r.returncode, (r.stderr.strip().splitlines() or ["?"])[-1])}
        print(json.dumps(dict(res, name=name), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
