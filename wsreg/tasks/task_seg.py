import sys
import os
import json
import time
import torch
import torch.nn.functional as Fn
from wsreg.data import load_idx, make_canvases
from wsreg.models import NUM_CLASSES as NCL, UNet

arch, epochs, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if os.environ.get("REQUIRE_CUDA") == "1" and device.type != "cuda":
    raise RuntimeError("REQUIRE_CUDA=1, but CUDA is not available")
if device.type == "cuda":
    torch.cuda.manual_seed_all(0)
DATA = os.environ.get("MNIST_DIR", "/home/claude/data/mnist")
S, D = 40, 20

cache = os.environ.get("MNIST_SEG_CACHE", "/home/claude/data/mnist_seg40.pt")
if cache and os.path.exists(cache):
    xtr, ltr, xte, lte = torch.load(cache, map_location="cpu")
else:
    xa, ya = load_idx(os.path.join(DATA, "train-images-idx3-ubyte.gz")), load_idx(
        os.path.join(DATA, "train-labels-idx1-ubyte.gz")
    )
    xb, yb = load_idx(os.path.join(DATA, "t10k-images-idx3-ubyte.gz")), load_idx(
        os.path.join(DATA, "t10k-labels-idx1-ubyte.gz")
    )
    xtr, ltr = make_canvases(xa, ya, 12000, 1, canvas_size=S, digit_size=D)
    xte, lte = make_canvases(xb, yb, 2000, 2, canvas_size=S, digit_size=D)
    if cache:
        tmp_cache = f"{cache}.tmp"
        torch.save((xtr, ltr, xte, lte), tmp_cache)
        os.replace(tmp_cache, cache)

xtr, ltr, xte, lte = (t.to(device) for t in (xtr, ltr, xte, lte))


parts = arch.split("_")
c = int(parts[0][1:])
g = (int(parts[1]), int(parts[2]), "siren") if arch.startswith("g") else None
net = UNet(c, g).to(device)
lr = float(os.environ.get("LR", "3e-3" if g else "1e-3"))
opt = torch.optim.Adam(net.parameters(), lr=lr)
t_max = int(os.environ.get("T_MAX", str(epochs)))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, t_max)
gen = torch.Generator(device=device).manual_seed(3)
gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
run_config = {
    "task": "segmentation",
    "dataset": "mnist_canvas",
    "arch": arch,
    "epochs": epochs,
    "optimizer": "Adam",
    "learning_rate": lr,
    "scheduler": "CosineAnnealingLR",
    "scheduler_t_max": t_max,
    "batch_size": 32,
    "canvas_size": S,
    "digit_size": D,
    "model_seed": 0,
    "batch_order_seed": 3,
    "train_canvas_seed": 1,
    "validation_canvas_seed": 2,
    "torch_threads": torch.get_num_threads(),
    "device": str(device),
    "gpu_name": gpu_name,
}
print("seg %s | body params %d | lr %.0e | T_max %d | device %s%s" % (
    arch, net.body_params(), lr, t_max, device, " (%s)" % gpu_name if gpu_name else ""), flush=True)


def evaluate():
    net.eval()
    inter = torch.zeros(NCL, device=device)
    union = torch.zeros(NCL, device=device)
    tl = torch.zeros((), device=device)
    fg_s, fg_l = [], []
    with torch.no_grad():
        for i in range(0, len(xte), 200):
            lg = net(xte[i:i + 200].unsqueeze(1))
            lb = lte[i:i + 200]
            tl += Fn.cross_entropy(lg, lb, reduction="sum")
            pr = lg.argmax(1)
            for k in range(NCL):
                inter[k] += ((pr == k) & (lb == k)).sum()
                union[k] += ((pr == k) | (lb == k)).sum()
            fg_s.append((1 - torch.softmax(lg, 1)[:, 0]).flatten()[::7])
            fg_l.append((lb > 0).flatten()[::7])
    s, l = torch.cat(fg_s), torch.cat(fg_l)
    r = s.argsort().argsort().float() + 1
    npos = l.sum().float()
    au = float((r[l].sum() - npos * (npos + 1) / 2) / (npos * (len(l) - npos)))
    iou = inter / union.clamp(min=1)
    net.train()
    return float(tl / lte.numel()), float(iou.mean()), float(iou[1:].mean()), au


C = {"epoch": [], "train_loss": [], "val_loss": [], "val_miou": [], "val_miou_digits": [], "val_fg_auroc": []}
t0 = time.time()
for ep in range(epochs):
    order = torch.randperm(len(xtr), generator=gen, device=device)
    tl, nb = torch.zeros((), device=device), 0
    for i in range(0, len(order), 32):
        idx = order[i:i + 32]
        loss = Fn.cross_entropy(net(xtr[idx].unsqueeze(1)), ltr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        tl += loss.detach()
        nb += 1
    sched.step()
    vl, miou, miou_d, au = evaluate()
    for k, v in zip(C, [ep + 1, float(tl / nb), vl, miou, miou_d, au]):
        C[k].append(v)
    print("epoch %d | train loss %.4f | test loss %.4f | mIoU %.3f (digits only %.3f) | foreground AUROC %.5f | %.0fs" % (
        ep + 1, float(tl / nb), vl, miou, miou_d, au, time.time() - t0), flush=True)
    json.dump({"arch": arch, "body_params": net.body_params(), "config": run_config, "curve": C}, open(out, "w"))

weights_path = os.path.splitext(out)[0] + ".pt"
torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, weights_path)
print("saved weights: %s" % weights_path, flush=True)
