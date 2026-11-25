import gzip

import torch
import torch.nn.functional as Fn


CANVAS_SIZE = 40
DIGIT_SIZE = 20


def load_idx(path):
    with gzip.open(path, "rb") as file:
        content = file.read()
    dimensions_count = int.from_bytes(content[:4], "big") & 0xFF
    dimensions = [
        int.from_bytes(content[4 + 4 * i:8 + 4 * i], "big")
        for i in range(dimensions_count)
    ]
    payload = content[4 + 4 * dimensions_count:]
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8).view(*dimensions)


def make_canvases(
    images,
    labels,
    count,
    seed,
    canvas_size=CANVAS_SIZE,
    digit_size=DIGIT_SIZE,
):
    generator = torch.Generator().manual_seed(seed)
    resized = Fn.interpolate(
        images.float().unsqueeze(1) / 255,
        size=(digit_size, digit_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)
    canvases = torch.zeros(count, canvas_size, canvas_size)
    masks = torch.zeros(count, canvas_size, canvas_size, dtype=torch.long)
    digit_counts = torch.randint(1, 4, (count,), generator=generator)

    for i in range(count):
        for _ in range(int(digit_counts[i])):
            image_index = int(torch.randint(0, len(resized), (1,), generator=generator))
            row, column = [
                int(value)
                for value in torch.randint(
                    0, canvas_size - digit_size + 1, (2,), generator=generator
                )
            ]
            digit = resized[image_index]
            canvas_region = canvases[
                i, row:row + digit_size, column:column + digit_size
            ]
            canvas_region.copy_(torch.maximum(canvas_region, digit))
            foreground = digit > 0.3
            mask_region = masks[
                i, row:row + digit_size, column:column + digit_size
            ]
            mask_region[foreground] = int(labels[image_index]) + 1

    return canvases, masks
