import sys
import os
import gzip
import json
import time
import torch
import torch.nn.functional as Fn
from wsreg.models import Net

dataset, arch, epochs, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if os.environ.get("REQUIRE_CUDA") == "1" and device.type != "cuda":
    raise RuntimeError("REQUIRE_CUDA=1, but CUDA is not available")
if device.type == "cuda":
    torch.cuda.manual_seed_all(0)
DATA = {
    "mnist": os.environ.get("MNIST_DIR", "/home/claude/data/mnist"),
    "fmnist": os.environ.get("FMNIST_DIR", "/home/claude/data/fmnist"),
}[dataset]


def load_idx(name):
    with gzip.open(os.path.join(DATA, name), "rb") as f:
        b = f.read()
    nd = int.from_bytes(b[:4], "big") & 0xFF
    dims = [int.from_bytes(b[4 + 4 * i:8 + 4 * i], "big") for i in range(nd)]
    return torch.frombuffer(bytearray(b[4 + 4 * nd:]), dtype=torch.uint8).view(*dims)


xtr = (load_idx("train-images-idx3-ubyte.gz").float() / 255).to(device)
ytr = load_idx("train-labels-idx1-ubyte.gz").long().to(device)
xte = (load_idx("t10k-images-idx3-ubyte.gz").float() / 255).to(device)
yte = load_idx("t10k-labels-idx1-ubyte.gz").long().to(device)
net = Net(arch, 10).to(device)
n_body = sum(p.numel() for p in net.body.parameters())
lr = float(os.environ.get("LR", "3e-3" if arch.startswith("g") else "1e-3"))
opt = torch.optim.Adam(net.parameters(), lr=lr)
scheduler_key = os.environ.get("LR_SCHEDULER", "cosine").lower()
if scheduler_key == "cosine":
    scheduler_name = "CosineAnnealingLR"
    scheduler_t_max = epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
elif scheduler_key == "constant":
    scheduler_name = "constant"
    scheduler_t_max = None
    sched = None
elif scheduler_key == "linear":
    scheduler_name = "linear_decay"
    scheduler_t_max = None
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda epoch: max(0.0, 1.0 - epoch / epochs))
else:
    raise ValueError("LR_SCHEDULER must be one of: cosine, constant, linear")
gen = torch.Generator(device=device).manual_seed(3)
gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
print("%s %s | body params %d | lr %.0e | device %s%s" % (
    dataset, arch, n_body, lr, device, " (%s)" % gpu_name if gpu_name else ""), flush=True)


def macro_auroc(p, y):
    s = 0.0
    for c in range(10):
        sc, lab = p[:, c], (y == c)
        r = sc.argsort().argsort().float() + 1
        npos = lab.sum().float()
        s += float((r[lab].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos)))
    return s / 10


import torch.nn as nn
RECAL = int(os.environ.get("RECAL", "1"))
recal_idx = torch.randperm(
    len(xtr),
    generator=torch.Generator(device=device).manual_seed(9),
    device=device,
)[:5120]
run_config = {
    "task": "classification",
    "dataset": dataset,
    "arch": arch,
    "epochs": epochs,
    "optimizer": "Adam",
    "learning_rate": lr,
    "scheduler": scheduler_name,
    "scheduler_t_max": scheduler_t_max,
    "scheduler_decay_epochs": epochs if scheduler_key == "linear" else None,
    "batch_size": 128,
    "eval_batch_size": 1000,
    "recalibration": bool(RECAL),
    "recalibration_samples": len(recal_idx) if RECAL else 0,
    "model_seed": 0,
    "batch_order_seed": 3,
    "recalibration_seed": 9,
    "torch_threads": torch.get_num_threads(),
    "device": str(device),
    "gpu_name": gpu_name,
}


def recalibrate():
    bns = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    net.train()
    with torch.no_grad():
        for i in range(0, len(recal_idx), 256):
            net(xtr[recal_idx[i:i + 256]])
    for m in bns:
        m.momentum = 0.1


C = {"epoch": [], "lr": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_auroc": []}
t0 = time.time()
for ep in range(epochs):
    net.train()
    epoch_lr = opt.param_groups[0]["lr"]
    order = torch.randperm(len(xtr), generator=gen, device=device)
    tl, nb = torch.zeros((), device=device), 0
    for i in range(0, len(order), 128):
        idx = order[i:i + 128]
        loss = Fn.cross_entropy(net(xtr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        tl += loss.detach()
        nb += 1
    if sched is not None:
        sched.step()
    if RECAL:
        recalibrate()
    net.eval()
    with torch.no_grad():
        lg = torch.cat([net(xte[i:i + 1000]) for i in range(0, len(xte), 1000)])
    C["epoch"].append(ep + 1)
    C["lr"].append(epoch_lr)
    C["train_loss"].append(float(tl / nb))
    C["val_loss"].append(float(Fn.cross_entropy(lg, yte)))
    C["val_acc"].append(float((lg.argmax(1) == yte).float().mean()))
    C["val_auroc"].append(macro_auroc(torch.softmax(lg, 1), yte))
    print("epoch %d | lr %.2e | train loss %.4f | test loss %.4f | test acc %.4f | test AUROC %.5f | %.0fs" % (
        ep + 1, epoch_lr, C["train_loss"][-1], C["val_loss"][-1], C["val_acc"][-1], C["val_auroc"][-1], time.time() - t0), flush=True)
    json.dump({"dataset": dataset, "arch": arch, "body_params": n_body, "recal": RECAL, "config": run_config, "curve": C}, open(out, "w"))
torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, out.replace(".json", ".pt"))
