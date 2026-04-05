"""FedPara — Low-Rank Hadamard Product for Communication-Efficient FL.

Reference: Hyeon-Woo et al., "FedPara: Low-Rank Hadamard Product for
Communication-Efficient Federated Learning", ICLR 2022.

Re-parameterizes weight matrices as W = (X1 @ Y1^T) ⊙ (X2 @ Y2^T),
achieving full-rank expressiveness with low-rank communication cost.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


class FedParaLayer(nn.Module):
    """A single layer re-parameterized via Hadamard product of two low-rank factors."""

    def __init__(self, in_features: int, out_features: int, rank: int = 4) -> None:
        super().__init__()
        self.X1 = nn.Parameter(torch.randn(out_features, rank) * 0.01)
        self.Y1 = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.X2 = nn.Parameter(torch.randn(out_features, rank) * 0.01)
        self.Y2 = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = (self.X1 @ self.Y1.T) * (self.X2 @ self.Y2.T)
        return x @ W.T + self.bias


@register_strategy("fedpara")
class FedPara(FedAvg):
    """FedPara strategy — standard FedAvg aggregation on low-rank factors.

    The communication savings come from the model architecture (FedParaLayer)
    rather than the aggregation rule.  Use ``FedParaLayer`` to replace
    ``nn.Linear`` layers in your model.
    """
    pass
