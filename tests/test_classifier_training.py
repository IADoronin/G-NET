import torch

from wsreg.models.weight_mlp import N_PARAMS
from wsreg.tasks import eval_classifiers, train_classifiers


def test_classifier_training_and_evaluation_smoke():
    generator = torch.Generator().manual_seed(7)
    images = torch.rand(4, 28, 28, generator=generator)

    params = train_classifiers(
        images[:2],
        images[2:],
        n_seeds=1,
        seed=11,
        steps=1,
        n_neg=2,
        augment=False,
    )
    scores = eval_classifiers(params, images[:2], images[2:])

    assert params.shape == (1, N_PARAMS)
    assert torch.isfinite(params).all()
    assert len(scores) == 1
    assert 0.0 <= scores[0] <= 1.0
