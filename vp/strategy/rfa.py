"""RFA — Robust Federated Aggregation via Geometric Median.

Reference: Pillutla et al., "Robust Aggregation for Federated Learning",
IEEE TSP 2022.  Uses the smoothed Weiszfeld algorithm.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


def _weighted_geometric_median(
    stacked: torch.Tensor,
    weights: torch.Tensor,
    max_iter: int = 20,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Smoothed Weiszfeld algorithm for weighted geometric median.

    Parameters
    ----------
    stacked : (n, *shape)
    weights : (n,)  non-negative, sums to 1
    """
    # Flatten to (n, d)
    n = stacked.shape[0]
    orig_shape = stacked.shape[1:]
    device = stacked.device
    flat = stacked.reshape(n, -1).float()
    w = weights.float().to(device)

    # Initialise with weighted mean
    v = (flat * w.unsqueeze(1)).sum(dim=0)

    for _ in range(max_iter):
        dists = (flat - v.unsqueeze(0)).norm(dim=1)  # (n,)
        inv_dists = w / dists.clamp(min=eps)          # (n,)
        v_new = (flat * inv_dists.unsqueeze(1)).sum(0) / inv_dists.sum()
        if (v_new - v).norm() < eps:
            break
        v = v_new

    return v.reshape(orig_shape)


@register_strategy("rfa")
class RFA(FedAvg):
    """Robust Federated Aggregation using geometric median.

    Parameters
    ----------
    weiszfeld_iter : int
        Number of Weiszfeld iterations for geometric median.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        weiszfeld_iter: int = 20,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.weiszfeld_iter = weiszfeld_iter

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        total = sum(r.num_samples for r in client_results) or len(client_results)
        weights = torch.tensor(
            [r.num_samples / total for r in client_results]
        )

        aggregated: dict[str, Any] = {}
        for key in client_results[0].parameters:
            stacked = torch.stack(
                [r.parameters[key].float() for r in client_results]
            )
            aggregated[key] = _weighted_geometric_median(
                stacked, weights, max_iter=self.weiszfeld_iter
            )
        return aggregated
