import torch


_SHIFT_MAPS = {}


def _shift_maps(height, width, max_shift):
    key = (height, width, max_shift)
    if key not in _SHIFT_MAPS:
        base = torch.arange(height * width).view(height, width)
        maps = []
        for shift_y in range(-max_shift, max_shift + 1):
            for shift_x in range(-max_shift, max_shift + 1):
                maps.append(
                    torch.roll(
                        base,
                        shifts=(shift_y, shift_x),
                        dims=(0, 1),
                    ).flatten()
                )
        _SHIFT_MAPS[key] = torch.stack(maps)
    return _SHIFT_MAPS[key]


def random_shift(images, generator, max_shift=2):
    count, height, width = images.shape
    maps = _shift_maps(height, width, max_shift)
    choices = torch.randint(0, maps.shape[0], (count,), generator=generator)
    return (
        images.reshape(count, height * width)
        .gather(1, maps[choices])
        .view(count, height, width)
    )


def load_data(path):
    return torch.load(path)


def class_images(images, labels, class_id):
    return images[labels == class_id]
