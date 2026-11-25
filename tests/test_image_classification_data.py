import torch

from wsreg.data import class_images, random_shift


def test_random_shift_is_seeded_and_preserves_pixels():
    images = torch.arange(2 * 5 * 5).reshape(2, 5, 5)

    first = random_shift(images, torch.Generator().manual_seed(3), max_shift=1)
    second = random_shift(images, torch.Generator().manual_seed(3), max_shift=1)

    assert torch.equal(first, second)
    assert torch.equal(first.flatten().sort().values, images.flatten().sort().values)


def test_class_images_selects_matching_labels():
    images = torch.arange(3 * 4).reshape(3, 4)
    labels = torch.tensor([2, 1, 2])

    assert torch.equal(class_images(images, labels, 2), images[[0, 2]])
