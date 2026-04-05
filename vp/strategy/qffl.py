"""q-FFL — Fair Resource Allocation in Federated Learning.

Reference: Li et al., "Fair Resource Allocation in Federated Learning",
ICLR 2020.

Reweights clients by F_k(w)^q so that clients with higher loss
receive more influence, promoting fairness.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("qffl")
class qFFL(FedAvg):
    """q-Fair Federated Learning.

    Parameters
    ----------
    q : float
        Fairness parameter.  q=0 is standard FedAvg; larger q gives
        more weight to clients with higher loss.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        q: float = 1.0,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        if q < 0:
            raise ValueError("q must be >= 0")
        self.q = q

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        losses = torch.tensor([
            max(r.metrics.get("loss", 1.0), 1e-8) for r in client_results
        ])
        # Weights proportional to F_k^q
        weights = losses ** self.q
        weights = weights / weights.sum()

        aggregated: dict[str, Any] = {}
        for key in client_results[0].parameters:
            weighted = torch.zeros_like(client_results[0].parameters[key], dtype=torch.float)
            for i, r in enumerate(client_results):
                weighted += r.parameters[key].float() * weights[i].item()
            aggregated[key] = weighted
        return aggregated
