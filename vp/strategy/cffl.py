"""CFFL — Collaborative Fairness in Federated Learning.

Reference: Lyu et al., "Collaborative Fairness in Federated Learning", 2020.

Reputation-based incentive mechanism: clients that contribute more
(measured by validation accuracy) receive a better aggregated model.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("cffl")
class CFFL(FedAvg):
    """Collaborative Fairness via reputation-based aggregation.

    Parameters
    ----------
    beta : float
        Punishment factor for the sinh reputation function.
    momentum : float
        Smoothing between historical and current reputation.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        beta: float = 1.0,
        momentum: float = 0.5,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.beta = beta
        self.momentum = momentum
        self._reputations: dict[str, float] = {}

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        # Compute current-round reputations from validation accuracy or loss
        for r in client_results:
            acc = r.metrics.get("accuracy", 1.0 - r.metrics.get("loss", 0.5))
            rep_new = math.sinh(self.beta * acc)
            if r.node_id in self._reputations:
                rep = self.momentum * self._reputations[r.node_id] + (1 - self.momentum) * rep_new
            else:
                rep = rep_new
            self._reputations[r.node_id] = rep

        # Reputation-weighted aggregation
        total_rep = sum(self._reputations.get(r.node_id, 1.0) for r in client_results)
        if total_rep == 0:
            total_rep = len(client_results)

        aggregated: dict[str, Any] = {}
        for key in client_results[0].parameters:
            weighted = torch.zeros_like(client_results[0].parameters[key], dtype=torch.float)
            for r in client_results:
                w = self._reputations.get(r.node_id, 1.0) / total_rep
                weighted += r.parameters[key].float() * w
            aggregated[key] = weighted
        return aggregated
