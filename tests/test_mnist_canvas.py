import gzip

import torch

from wsreg.data import load_idx, make_canvases


def test_load_idx_reads_gzip_header_and_payload(tmp_path):
    expected = torch.arange(24, dtype=torch.uint8).reshape(2, 3, 4)
    path = tmp_path / "tiny-images.idx.gz"
    header = bytes((0, 0, 8, expected.ndim))
    dimensions = b"".join(size.to_bytes(4, "big") for size in expected.shape)

    with gzip.open(path, "wb") as file:
        file.write(header + dimensions + expected.numpy().tobytes())

    assert torch.equal(load_idx(path), expected)


def test_make_canvases_is_seeded_and_returns_valid_labels():
    images = torch.arange(2 * 28 * 28, dtype=torch.uint8).reshape(2, 28, 28)
    labels = torch.tensor([3, 8])

    first_images, first_labels = make_canvases(images, labels, 4, seed=11)
    second_images, second_labels = make_canvases(images, labels, 4, seed=11)

    assert first_images.shape == (4, 40, 40)
    assert first_labels.shape == (4, 40, 40)
    assert torch.equal(first_images, second_images)
    assert torch.equal(first_labels, second_labels)
    assert first_labels.min() >= 0
    assert first_labels.max() <= 10
