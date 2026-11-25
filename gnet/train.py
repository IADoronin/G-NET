import os
import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import data as D
from .nets import build, gconvs
from .budget import body_params


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def macro_auroc(prob, y, ncls):
    s, n = 0.0, 0
    for c in range(ncls):
        lab = y == c
        npos = int(lab.sum())
        if npos == 0 or npos == len(y):
            continue
        r = prob[:, c].argsort().argsort().double() + 1
        s += float((r[lab].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos)))
        n += 1
    return s / max(n, 1)


def autocast(device, amp):
    return torch.autocast(device_type=device, dtype=torch.float16, enabled=amp)


@torch.no_grad()
def evaluate(net, loader, ncls, amp):
    net.eval()
    tl, correct, n, probs, ys = 0.0, 0, 0, [], []
    for xb, yb in loader.epoch(0, shuffle=False):
        with autocast(xb.device.type, amp):
            lg = net(xb)
        lg = lg.float()
        tl += float(F.cross_entropy(lg, yb, reduction="sum"))
        correct += int((lg.argmax(1) == yb).sum())
        n += len(yb)
        probs.append(torch.softmax(lg, 1))
        ys.append(yb)
    net.train()
    return tl / n, correct / n, macro_auroc(torch.cat(probs), torch.cat(ys), ncls)


@torch.no_grad()
def recalibrate(net, loader, nb, amp):
    bns = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    net.train()
    for i, (xb, _) in enumerate(loader.epoch(10 ** 6, shuffle=True)):
        if i >= nb:
            break
        with autocast(xb.device.type, amp):
            net(xb)
    for m in bns:
        m.momentum = 0.1


@torch.no_grad()
def kernel_stats(net):
    out = []
    for li, c in enumerate(gconvs(net)):
        w = c.weight().float().flatten(1)
        sv = torch.linalg.svdvals(w)
        er = float(sv.sum() ** 2 / (sv ** 2).sum())
        corr = float("nan")
        if w.shape[0] > 1:
            cm = torch.corrcoef(w)
            off = cm[~torch.eye(len(cm), dtype=torch.bool, device=cm.device)]
            corr = float(off.abs().nanmean())
        out.append({"layer": li, "shape": list(c.weight().shape), "eff_rank": er, "max_rank": min(w.shape), "mean_abs_corr": corr})
    return out


def grad_scaler(amp):
    try:
        return torch.amp.GradScaler("cuda", enabled=amp)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=amp)


def run(cfg, out, data_root, device=None, log=print):
    name = cfg["name"]
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    res_path = os.path.join(d, "result.json")
    if os.path.exists(res_path):
        return json.load(open(res_path))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg.get("amp", True)) and device == "cuda"
    atomic_json(cfg, os.path.join(d, "config.json"))
    train, test, ncls, in_ch = D.get(cfg["dataset"], data_root, device, cfg.get("batch", 128), cfg.get("val", False), cfg["seed"])
    torch.manual_seed(cfg["seed"])
    net = build(cfg["arch"], cfg["spec"], ncls, in_ch).to(device)
    if cfg["opt"] == "sgd":
        opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=0.9, nesterov=True, weight_decay=cfg.get("wd", 5e-4))
    else:
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    spe = len(train)
    total = cfg["epochs"] * spe
    warm = spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = grad_scaler(amp)
    curve, start, t_used = [], 0, 0.0
    ck = os.path.join(d, "ckpt.pt")
    if os.path.exists(ck):
        try:
            s = torch.load(ck, map_location=device, weights_only=False)
            net.load_state_dict(s["net"])
            opt.load_state_dict(s["opt"])
            sched.load_state_dict(s["sched"])
            scaler.load_state_dict(s["scaler"])
            curve, start, t_used = s["curve"], s["epoch"], s["time"]
            log("[%s] resume from epoch %d" % (name, start))
        except Exception as e:
            log("[%s] checkpoint unreadable (%r), starting over" % (name, e))
            curve, start, t_used = [], 0, 0.0
    P = body_params(net)
    log("[%s] body params %d | %s %g | %d epochs | device %s | amp %s" % (name, P, cfg["opt"], cfg["lr"], cfg["epochs"], device, amp))
    diverged = False
    for ep in range(start, cfg["epochs"]):
        t0 = time.time()
        tl, tc, tn = 0.0, 0, 0
        wl, wn = 0.0, 0
        for i, (xb, yb) in enumerate(train.epoch(ep)):
            with autocast(xb.device.type, amp):
                lg = net(xb)
                loss = F.cross_entropy(lg.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            lv = float(loss.detach())
            tl += lv * len(yb)
            tc += int((lg.argmax(1) == yb).sum())
            tn += len(yb)
            wl, wn = wl + lv, wn + 1
            if wn >= cfg.get("log_every", 50) or i + 1 == spe:
                with open(os.path.join(d, "steps.jsonl"), "a") as f:
                    f.write(json.dumps({"epoch": ep + (i + 1) / spe, "step": ep * spe + i + 1, "train_loss_step": wl / wn,
                                        "lr": sched.get_last_lr()[0], "time": t_used + time.time() - t0}) + "\n")
                wl, wn = 0.0, 0
        if not math.isfinite(tl):
            diverged = True
            log("[%s] diverged at epoch %d" % (name, ep + 1))
            break
        if cfg.get("recal", True):
            recalibrate(net, train, 20, amp)
        vl, va, vau = evaluate(net, test, ncls, amp)
        t_used += time.time() - t0
        row = {"epoch": ep + 1, "train_loss": tl / tn, "train_acc": tc / tn, "eval_loss": vl, "eval_acc": va, "eval_auroc": vau,
               "lr": sched.get_last_lr()[0], "time": t_used}
        curve.append(row)
        atomic_save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                     "curve": curve, "epoch": ep + 1, "time": t_used}, ck)
        with open(os.path.join(d, "log.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        log("[%s] ep %d/%d | train loss %.4f acc %.4f | %s loss %.4f acc %.4f auroc %.4f | %.0fs" % (
            name, ep + 1, cfg["epochs"], row["train_loss"], row["train_acc"], "val" if cfg.get("val") else "test", vl, va, vau, t_used))
    res = {"name": name, "cfg": cfg, "body_params": P, "done": True, "diverged": diverged, "final": curve[-1] if curve else None,
           "curve": curve, "time": t_used, "device": torch.cuda.get_device_name() if device == "cuda" else device}
    if not diverged:
        res["kernel_stats"] = kernel_stats(net)
        torch.save(net.state_dict(), os.path.join(d, "final.pt"))
    atomic_json(res, res_path)
    if os.path.exists(ck):
        os.remove(ck)
    with open(os.path.join(out, "progress.jsonl"), "a") as f:
        f.write(json.dumps({"name": name, "params": P, "acc": res["final"]["eval_acc"] if res["final"] else None, "time": t_used, "diverged": diverged}) + "\n")
    return res
