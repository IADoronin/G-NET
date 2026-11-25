import torch.nn as nn


def conv_block(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1),
        nn.BatchNorm2d(co),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )
