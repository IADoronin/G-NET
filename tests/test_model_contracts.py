import pytest
import torch

from pretrain2_net import Net as LegacyNet
from wsreg.models import GDeltaBody, Net


ARCHITECTURES = (
    "res16",
    "gres16_30_20",
    "res6",
    "gres16_10_10",
    "sgres16_60_30",
    "res4",
    "g16_30_20",
    "conv16",
    "conv16c",
    "fc64-32c",
)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_classifier_architecture_returns_finite_logits(arch):
    torch.set_num_threads(1)
    model = Net(arch, 10).eval()

    with torch.inference_mode():
        logits = model(torch.zeros(2, 1, 28, 28))

    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_legacy_module_reexports_packaged_model():
    assert LegacyNet is Net


def test_classifier_state_dict_names_remain_compatible():
    resnet_keys = set(Net("res4", 10).state_dict())
    generated_resnet_keys = set(Net("gres4_8_6", 10).state_dict())
    shared_resnet_keys = set(Net("sgres4_8_6", 10).state_dict())
    generated_cnn_keys = set(Net("g4_8_6", 10).state_dict())

    assert {"body.stem.w", "body.blocks.0.c1.w", "head.weight"} <= resnet_keys
    assert "body.stem.g.Uo.weight" in generated_resnet_keys
    assert "body.gs.Uo.weight" in shared_resnet_keys
    assert "body.gl.0.Uo.weight" in generated_cnn_keys


@pytest.mark.parametrize("arch", ["res4", "gres4_8_6", "sgres4_8_6"])
def test_resnet_variants_support_backward(arch):
    torch.set_num_threads(1)
    model = Net(arch, 10).train()
    logits = model(torch.randn(2, 1, 28, 28))

    logits.square().mean().backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]

    assert logits.shape == (2, 10)
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_generated_delta_body_trains_generators_only():
    plain = Net("conv16", 10).body
    body = GDeltaBody(plain, 8, 6)
    features = body(torch.randn(2, 1, 28, 28))

    features.square().mean().backward()

    assert features.shape == (2, 16)
    assert all(parameter.grad is None for parameter in plain.parameters())
    assert any(parameter.grad is not None for parameter in body.gl.parameters())
