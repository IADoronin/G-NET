import math
import torch
import torch.nn.functional as Fn

_K = {}


def _gauss_kernel(sigma):
    if sigma not in _K:
        r = int(3 * sigma)
        t = torch.arange(-r, r + 1, dtype=torch.float32)
        k = torch.exp(-t ** 2 / (2 * sigma ** 2))
        _K[sigma] = (k / k.sum())
    return _K[sigma]


def handwriting_aug(x, gen, rot=15.0, shear=0.3, scale=(0.8, 1.2), shift=3.0, elastic_alpha=12.0, elastic_sigma=4.0, thick_p=0.2, pix_drop=0.0):
    n, h, w = x.shape
    u = lambda lo, hi: torch.rand(n, generator=gen) * (hi - lo) + lo
    a = u(-rot, rot) * math.pi / 180
    sh = u(-shear, shear)
    sx, sy = u(*scale), u(*scale)
    tx, ty = u(-shift, shift) * 2 / w, u(-shift, shift) * 2 / h
    c, s = torch.cos(a), torch.sin(a)
    m00, m01 = c * sx, (-s + sh * c) * sy
    m10, m11 = s * sx, (c + sh * s) * sy
    det = m00 * m11 - m01 * m10
    i00, i01, i10, i11 = m11 / det, -m01 / det, -m10 / det, m00 / det
    theta = torch.stack([torch.stack([i00, i01, -(i00 * tx + i01 * ty)], 1), torch.stack([i10, i11, -(i10 * tx + i11 * ty)], 1)], 1)
    grid = Fn.affine_grid(theta, (n, 1, h, w), align_corners=False)
    if elastic_alpha > 0:
        k = _gauss_kernel(elastic_sigma)
        r = (k.numel() - 1) // 2
        f = torch.rand(n, 2, h, w, generator=gen) * 2 - 1
        f = Fn.conv2d(Fn.pad(f.reshape(-1, 1, h, w), (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        f = Fn.conv2d(Fn.pad(f, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1)).view(n, 2, h, w)
        f = f / (f.flatten(1).abs().amax(1).view(n, 1, 1, 1) + 1e-8)
        disp = f * elastic_alpha / 10.0
        grid = grid + torch.stack([disp[:, 0] * 2 / w, disp[:, 1] * 2 / h], -1)
    out = Fn.grid_sample(x.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if thick_p > 0:
        r = torch.rand(n, generator=gen)
        dil = Fn.max_pool2d(out, 3, 1, 1)
        ero = -Fn.max_pool2d(-out, 3, 1, 1)
        out = torch.where((r < thick_p).view(n, 1, 1, 1), 0.5 * (dil + out), out)
        out = torch.where(((r >= thick_p) & (r < 2 * thick_p)).view(n, 1, 1, 1), 0.5 * (ero + out), out)
    if pix_drop > 0:
        out = out * (torch.rand(out.shape, generator=gen) >= pix_drop).float()
    return out.squeeze(1).clamp(0, 1)


def handwriting_aug_s(x, gen):
    k = x.shape[-1] / 28.0
    return handwriting_aug(x, gen, shift=3.0 * k, elastic_alpha=12.0 * k, elastic_sigma=4.0 * k)
