import torch
import torch.nn.functional as Fn

from wsreg.data.image_classification import random_shift
from wsreg.models.weight_mlp import D_IN, forward, init_params


N_TRAIN_POS = 16


def train_classifiers(
    x_pos,
    neg_pool,
    n_seeds,
    seed,
    steps=200,
    lr=3e-3,
    n_neg=128,
    augment=True,
    device="cpu",
    init=None,
    reg_fn=None,
    lam=0.0,
    return_trace=False,
    grad_mask=None,
):
    generator = torch.Generator().manual_seed(seed)
    if init is None:
        params = init_params(n_seeds, generator).to(device)
    else:
        params = init.clone().to(device)
    params.requires_grad_(True)
    optimizer = torch.optim.Adam([params], lr=lr)
    trace = []
    for step in range(steps):
        indices = torch.randint(0, neg_pool.shape[0], (n_neg,), generator=generator)
        batch = torch.cat([x_pos, neg_pool[indices]], 0)
        if augment:
            batch = random_shift(batch, generator)
        batch = batch.reshape(batch.shape[0], -1).to(device)
        labels = torch.cat(
            [torch.ones(x_pos.shape[0]), torch.zeros(n_neg)]
        ).to(device)
        logits = forward(params, batch)
        positive_weight = n_neg / x_pos.shape[0]
        weights = torch.where(
            labels > 0.5,
            torch.full_like(labels, positive_weight),
            torch.ones_like(labels),
        )
        loss = (
            Fn.binary_cross_entropy_with_logits(
                logits,
                labels.expand_as(logits),
                reduction="none",
            )
            * weights
        ).sum(-1) / weights.sum()
        total = loss.sum()
        if reg_fn is not None and lam > 0:
            total = total + lam * reg_fn(params).sum()
        optimizer.zero_grad()
        total.backward()
        if grad_mask is not None:
            params.grad.mul_(grad_mask)
        optimizer.step()
        if return_trace and step % 20 == 0:
            trace.append(params.detach().clone())
    if return_trace:
        return params.detach(), trace
    return params.detach()


def auroc(scores, labels):
    order = torch.argsort(scores)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float32)
    positive_count = labels.sum()
    negative_count = len(labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        return float("nan")
    return float(
        (
            ranks[labels > 0.5].sum()
            - positive_count * (positive_count + 1) / 2
        )
        / (positive_count * negative_count)
    )


@torch.no_grad()
def eval_classifiers(params, x_pos_test, x_neg_test, device="cpu"):
    images = torch.cat([x_pos_test, x_neg_test], 0).reshape(-1, D_IN).to(device)
    labels = torch.cat(
        [torch.ones(x_pos_test.shape[0]), torch.zeros(x_neg_test.shape[0])]
    )
    logits = forward(params, images).cpu()
    return [auroc(logits[index], labels) for index in range(logits.shape[0])]
