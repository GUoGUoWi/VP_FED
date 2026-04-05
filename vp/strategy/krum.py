"""Krum / Multi-Krum — Byzantine-robust aggregation.

Reference: Blanchard et al., "Machine Learning with Adversaries:
Byzantine Tolerant Gradient Descent", NeurIPS 2017.

Krum selects the client update whose sum of distances to its nearest
neighbours is minimal.  Multi-Krum selects the top-m such updates and
averages them.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


def _flatten(params: dict[str, Any]) -> torch.Tensor:
    return torch.cat([p.float().reshape(-1) for p in params.values()])


def _krum_scores(
    vectors: list[torch.Tensor], n_byzantine: int
) -> list[float]:
    n = len(vectors)
    k = n - n_byzantine - 2
    if k < 1:
        k = 1
    scores: list[float] = []
    for i in range(n):
        dists = sorted(
            (vectors[i] - vectors[j]).norm().item()
            for j in range(n) if j != i
        )
        scores.append(sum(d ** 2 for d in dists[:k]))
    return scores


@register_strategy("krum")
class Krum(FedAvg):
    """Krum / Multi-Krum Byzantine-robust aggregation.

    Parameters
    ----------
    n_byzantine : int
        Assumed upper bound on the number of Byzantine clients.
    multi_k : int
        Number of top-scoring updates to average (1 = standard Krum).
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        n_byzantine: int = 0,
        multi_k: int = 1,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.n_byzantine = n_byzantine
        self.multi_k = multi_k

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        vectors = [_flatten(r.parameters) for r in client_results]
        scores = _krum_scores(vectors, self.n_byzantine)

        # Select top-m (lowest score)
        m = min(self.multi_k, len(client_results))
        indices = sorted(range(len(scores)), key=lambda i: scores[i])[:m]

        selected = [client_results[i] for i in indices]
        total = sum(r.num_samples for r in selected) or len(selected)

        aggregated: dict[str, Any] = {}
        first = selected[0].parameters
        for key in first:
            weighted = torch.zeros_like(first[key], dtype=torch.float)
            for r in selected:
                w = r.num_samples / total if total else 1.0 / len(selected)
                weighted += r.parameters[key].float() * w
            aggregated[key] = weighted
        return aggregated
