import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, shards, width = x.shape
        packed = x.transpose(0, 1).contiguous().reshape(shards, batch * width)
        return torch.relu(packed)


def get_inputs():
    return [torch.randn(4, 8, 16)]


def get_init_inputs():
    return []
