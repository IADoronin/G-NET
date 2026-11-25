import torch
import torch.nn.functional as Fn


D_IN = 784
H1 = 64
H2 = 32
SHAPES = [
    ("W1", (H1, D_IN)),
    ("b1", (H1,)),
    ("W2", (H2, H1)),
    ("b2", (H2,)),
    ("W3", (1, H2)),
    ("b3", (1,)),
]
N_PARAMS = sum(int(torch.tensor(shape).prod()) for _, shape in SHAPES)


def unflatten(params):
    output = {}
    offset = 0
    for name, shape in SHAPES:
        count = int(torch.tensor(shape).prod())
        output[name] = params[..., offset:offset + count].reshape(
            *params.shape[:-1], *shape
        )
        offset += count
    return output


def forward(params, images):
    weights = unflatten(params)
    hidden = Fn.relu(
        images @ weights["W1"].transpose(-1, -2)
        + weights["b1"].unsqueeze(-2)
    )
    hidden = Fn.relu(
        hidden @ weights["W2"].transpose(-1, -2)
        + weights["b2"].unsqueeze(-2)
    )
    return (
        hidden @ weights["W3"].transpose(-1, -2)
        + weights["b3"].unsqueeze(-2)
    ).squeeze(-1)


def init_params(count, generator):
    parameter_sets = []
    for _ in range(count):
        parts = []
        for name, shape in SHAPES:
            if name.startswith("W"):
                fan_in = shape[1]
                bound = (6.0 / fan_in) ** 0.5
                parts.append(
                    (torch.rand(shape, generator=generator) * 2 - 1).flatten()
                    * bound
                )
            else:
                parts.append(torch.zeros(shape))
        parameter_sets.append(torch.cat(parts))
    return torch.stack(parameter_sets)


def forward_drop(params, images, generator, drop_p):
    weights = unflatten(params)
    hidden = Fn.relu(
        images @ weights["W1"].transpose(-1, -2)
        + weights["b1"].unsqueeze(-2)
    )
    if drop_p > 0:
        hidden = hidden * (
            torch.rand(hidden.shape, generator=generator) >= drop_p
        ).float() / (1 - drop_p)
    hidden = Fn.relu(
        hidden @ weights["W2"].transpose(-1, -2)
        + weights["b2"].unsqueeze(-2)
    )
    if drop_p > 0:
        hidden = hidden * (
            torch.rand(hidden.shape, generator=generator) >= drop_p
        ).float() / (1 - drop_p)
    return (
        hidden @ weights["W3"].transpose(-1, -2)
        + weights["b3"].unsqueeze(-2)
    ).squeeze(-1)
