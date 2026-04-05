"""FFA-LoRA — Federated Feature Aggregation with Frozen-A LoRA.

Reference: Sun et al., "Improving LoRA in Privacy-preserving Federated
Learning", ICLR 2024.

Freezes the A matrix in LoRA (W = W0 + B @ A), trains only B.
This eliminates aggregation error from separately averaging B and A,
and halves communication cost.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn

from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


class FrozenLoRALinear(nn.Module):
    """LoRA linear layer with frozen A and trainable B.

    W_eff = W0 + B @ A  where A is frozen after init.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.W0 = nn.Linear(in_features, out_features, bias=bias)
        self.W0.requires_grad_(False)  # freeze pretrained weights

        self.A = nn.Parameter(torch.randn(rank, in_features) * 0.01, requires_grad=False)
        self.B = nn.Parameter(torch.zeros(out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W0(x) + (x @ self.A.T) @ self.B.T


@register_strategy("ffa_lora")
class FFALoRA(FedAvg):
    """FFA-LoRA strategy — FedAvg on trainable B matrices only.

    Use ``FrozenLoRALinear`` to replace ``nn.Linear`` layers.
    Only B parameters (requires_grad=True) are communicated.
    """
    pass
