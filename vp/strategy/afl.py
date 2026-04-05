"""AFL — Agnostic Federated Learning.

Reference: Mohri et al., "Agnostic Federated Learning", ICML 2019.

Minimax objective: optimise for the worst-case mixture of client
distributions.  Client weights are dynamically adjusted based on loss.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("afl")
class AFL(FedAvg):
    """Agnostic Federated Learning with dynamic client reweighting.

    Parameters
    ----------
    lambda_lr : float
        Learning rate for the adversarial weight update.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        lambda_lr: float = 0.1,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.lambda_lr = lambda_lr
        self._weights: torch.Tensor | None = None

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        n = len(client_results)
        if self._weights is None:
            self._weights = torch.ones(n) / n

        # Update adversarial weights based on client losses
        losses = torch.tensor([
            r.metrics.get("loss", 0.0) for r in client_results
        ])
        # Exponentiated gradient ascent on the mixture weights
        self._weights = self._weights * torch.exp(self.lambda_lr * losses)
        self._weights = self._weights / self._weights.sum()  # project to simplex

        # Weighted aggregation
        aggregated: dict[str, Any] = {}
        for key in client_results[0].parameters:
            weighted = torch.zeros_like(client_results[0].parameters[key], dtype=torch.float)
            for i, r in enumerate(client_results):
                weighted += r.parameters[key].float() * self._weights[i].item()
            aggregated[key] = weighted
        return aggregated
