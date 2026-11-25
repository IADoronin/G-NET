import torch

from augment import handwriting_aug as legacy_handwriting_aug
from wsreg.data import handwriting_aug, handwriting_aug_s


def test_legacy_augmentation_import_reexports_package_function():
    assert legacy_handwriting_aug is handwriting_aug


def test_handwriting_augmentation_is_seeded_and_bounded():
    images = torch.rand(2, 28, 28, generator=torch.Generator().manual_seed(4))

    first = handwriting_aug(images, torch.Generator().manual_seed(9))
    second = handwriting_aug(images, torch.Generator().manual_seed(9))
    scaled = handwriting_aug_s(images, torch.Generator().manual_seed(9))

    assert first.shape == images.shape
    assert torch.equal(first, second)
    assert torch.isfinite(first).all()
    assert first.min() >= 0
    assert first.max() <= 1
    assert scaled.shape == images.shape
