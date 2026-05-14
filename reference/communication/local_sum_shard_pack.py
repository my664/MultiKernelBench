import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.sum(dim=-1).transpose(0, 1).contiguous()


def get_inputs():
    return [torch.randn(4, 8, 16)]


def get_init_inputs():
    return []
