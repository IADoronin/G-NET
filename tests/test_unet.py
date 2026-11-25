import pytest
import torch

from wsreg.models import NUM_CLASSES, UNet


@pytest.mark.parametrize("generated", [None, (8, 6, "siren")])
def test_unet_forward_and_gradients(generated):
    torch.set_num_threads(1)
    model = UNet(4, generated)
    images = torch.randn(2, 1, 40, 40)

    logits = model(images)
    logits.square().mean().backward()

    assert logits.shape == (2, NUM_CLASSES, 40, 40)
    assert torch.isfinite(logits).all()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_unet_state_dict_keeps_legacy_parameter_names():
    plain_keys = set(UNet(4).state_dict())
    generated_keys = set(UNet(4, (8, 6, "siren")).state_dict())

    assert {"e1.w", "b.w", "head.weight"} <= plain_keys
    assert {"e1.g.Uo.weight", "b.g.Uo.weight", "head.weight"} <= generated_keys
