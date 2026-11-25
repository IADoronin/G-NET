import os
import gzip
import torch

STATS = {"cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
         "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
         "fmnist": ((0.2860,), (0.3530,)), "mnist": ((0.1307,), (0.3081,)), "fake": ((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))}
NCLS = {"cifar10": 10, "cifar100": 100, "fmnist": 10, "mnist": 10, "fake": 10}


def _idx(path):
    with gzip.open(path, "rb") as f:
        b = f.read()
    nd = int.from_bytes(b[:4], "big") % 256
    dims = [int.from_bytes(b[4 + 4 * i:8 + 4 * i], "big") for i in range(nd)]
    return torch.frombuffer(bytearray(b[4 + 4 * nd:]), dtype=torch.uint8).view(*dims)


def load(name, root):
    if name in ("cifar10", "cifar100"):
        import torchvision
        cls = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
        tr, te = cls(root, train=True, download=True), cls(root, train=False, download=True)
        f = lambda d: (torch.tensor(d.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(d.targets))
        return f(tr) + f(te)
    if name in ("fmnist", "mnist"):
        d = os.path.join(root, name)
        files = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
        if not all(os.path.exists(os.path.join(d, x)) for x in files):
            import torchvision
            cls = torchvision.datasets.FashionMNIST if name == "fmnist" else torchvision.datasets.MNIST
            tr, te = cls(root, train=True, download=True), cls(root, train=False, download=True)
            return tr.data.unsqueeze(1), tr.targets, te.data.unsqueeze(1), te.targets
        a, b, c, e = [_idx(os.path.join(d, x)) for x in files]
        return a.unsqueeze(1), b.long(), c.unsqueeze(1), e.long()
    if name == "fake":
        g = torch.Generator().manual_seed(0)
        y = torch.randint(0, 10, (2560,), generator=g)
        x = (torch.rand(2560, 3, 32, 32, generator=g) * 255).to(torch.uint8)
        x[:, 0, :4, :4] = (y * 25).to(torch.uint8)[:, None, None]
        return x[:2048], y[:2048], x[2048:], y[2048:]
    raise ValueError(name)


class Loader:
    def __init__(self, x, y, name, device, batch, augment, seed):
        self.x, self.y = x.to(device), y.to(device)
        m, s = STATS[name]
        self.mean = torch.tensor(m, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(s, device=device).view(1, -1, 1, 1)
        self.batch, self.augment, self.seed, self.device = batch, augment, seed, device
        self.crop = name in ("cifar10", "cifar100", "fake")

    def __len__(self):
        return (len(self.x) + self.batch - 1) // self.batch

    def norm(self, xb):
        return (xb.float() / 255 - self.mean) / self.std

    def aug(self, xb, g):
        n, c, h, w = xb.shape
        if self.crop:
            xp = torch.nn.functional.pad(xb, (4, 4, 4, 4))
            oy = torch.randint(0, 9, (n,), generator=g, device="cpu").to(self.device)
            ox = torch.randint(0, 9, (n,), generator=g, device="cpu").to(self.device)
            ar = torch.arange(h, device=self.device)
            rows = (oy[:, None] + ar[None, :])[:, None, :, None]
            cols = (ox[:, None] + ar[None, :])[:, None, None, :]
            xb = xp[torch.arange(n, device=self.device)[:, None, None, None], torch.arange(c, device=self.device)[None, :, None, None], rows, cols]
            flip = (torch.rand(n, generator=g, device="cpu") < 0.5).to(self.device)
            xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
        else:
            xp = torch.nn.functional.pad(xb, (2, 2, 2, 2))
            oy = int(torch.randint(0, 5, (1,), generator=g))
            ox = int(torch.randint(0, 5, (1,), generator=g))
            xb = xp[:, :, oy:oy + h, ox:ox + w]
        return xb

    def epoch(self, ep, shuffle=True):
        g = torch.Generator().manual_seed(self.seed * 100003 + ep)
        order = torch.randperm(len(self.x), generator=g).to(self.device) if shuffle else torch.arange(len(self.x), device=self.device)
        for i in range(0, len(order), self.batch):
            idx = order[i:i + self.batch]
            xb = self.x[idx]
            if self.augment:
                xb = self.aug(xb.float(), g)
            yield self.norm(xb), self.y[idx]


def get(name, root, device, batch, val, seed):
    xtr, ytr, xte, yte = load(name, root)
    if val:
        g = torch.Generator().manual_seed(12345)
        p = torch.randperm(len(xtr), generator=g)
        nv = len(xtr) // 10
        xte, yte = xtr[p[:nv]], ytr[p[:nv]]
        xtr, ytr = xtr[p[nv:]], ytr[p[nv:]]
    train = Loader(xtr, ytr, name, device, batch, True, seed)
    test = Loader(xte, yte, name, device, 1000, False, seed)
    return train, test, NCLS[name], xtr.shape[1]
