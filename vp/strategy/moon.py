"""MOON — Model-Contrastive Federated Learning.

Reference: Li et al., "Model-Contrastive Federated Learning", CVPR 2021.

Adds a contrastive loss that pulls the local model's representations
towards the global model (positive) and away from the previous local
model (negative).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("moon")
class MOON(FedAvg):
    """Model-Contrastive Federated Learning.

    Parameters
    ----------
    mu : float
        Weight of the contrastive loss relative to the task loss.
    temperature : float
        Temperature for the contrastive similarity.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        mu: float = 1.0,
        temperature: float = 0.5,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.mu = mu
        self.temperature = temperature
