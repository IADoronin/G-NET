import torch

from common import (
    D_IN as LEGACY_D_IN,
    N_PARAMS as LEGACY_N_PARAMS,
    forward as legacy_forward,
    init_params as legacy_init_params,
    N_TRAIN_POS as LEGACY_N_TRAIN_POS,
    class_images as legacy_class_images,
    eval_classifiers as legacy_eval_classifiers,
    load_data as legacy_load_data,
    random_shift as legacy_random_shift,
    train_classifiers as legacy_train_classifiers,
)
from wsreg.data.image_classification import class_images, load_data, random_shift
from wsreg.models.weight_mlp import D_IN, N_PARAMS, forward, init_params
from wsreg.tasks.classifier_training import (
    N_TRAIN_POS,
    eval_classifiers,
    train_classifiers,
)


def test_common_reexports_weight_mlp_api():
    assert LEGACY_D_IN == D_IN
    assert LEGACY_N_PARAMS == N_PARAMS
    assert legacy_forward is forward
    assert legacy_init_params is init_params


def test_common_reexports_data_and_training_helpers():
    assert LEGACY_N_TRAIN_POS == N_TRAIN_POS
    assert legacy_class_images is class_images
    assert legacy_load_data is load_data
    assert legacy_random_shift is random_shift
    assert legacy_train_classifiers is train_classifiers
    assert legacy_eval_classifiers is eval_classifiers


def test_batched_weight_vector_forward_and_gradient():
    params = init_params(2, torch.Generator().manual_seed(0)).requires_grad_()
    images = torch.zeros(3, D_IN)

    logits = forward(params, images)
    logits.sum().backward()

    assert params.shape == (2, N_PARAMS)
    assert logits.shape == (2, 3)
    assert params.grad is not None
    assert torch.isfinite(params.grad).all()
