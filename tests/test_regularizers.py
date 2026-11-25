import torch

from fdet import DetF as LegacyDetF
from fnet import InvariantF as LegacyInvariantF
from wsreg.models.weight_mlp import init_params
from wsreg.regularizers import DetF, InvariantF


def test_legacy_regularizer_imports_reexport_package_classes():
    assert LegacyDetF is DetF
    assert LegacyInvariantF is InvariantF


def test_invariant_regularizer_forward_and_gradient():
    params = init_params(2, torch.Generator().manual_seed(5))
    model = InvariantF(k=8, h=8, emb=8)
    embeddings = model(params)

    embeddings.square().mean().backward()

    assert embeddings.shape == (2, 8)
    assert torch.isfinite(embeddings).all()
    assert model.phi1[0].weight.grad is not None


def test_detector_forward_and_gradient():
    params = init_params(2, torch.Generator().manual_seed(6))
    model = DetF(d=6, h=8, k=8)
    embeddings = model(params)

    embeddings.square().mean().backward()

    assert embeddings.shape == (2, 6)
    assert torch.isfinite(embeddings).all()
    assert model.rho[0].weight.grad is not None
