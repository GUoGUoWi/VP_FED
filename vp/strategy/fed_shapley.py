"""Federated Shapley Value — Measuring Data Contribution in FL.

Reference: Wang et al., "A Principled Approach to Data Valuation for
Federated Learning", 2020.

Computes each client's marginal contribution using a Monte Carlo
approximation of the Shapley value.
"""

from __future__ import annotations

import itertools
import random
from typing import Any, Callable

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


def _federated_shapley(
    client_results: list[TrainResult],
    utility_fn: Callable[[list[TrainResult]], float],
    num_samples: int = 50,
) -> dict[str, float]:
    """Monte Carlo approximation of Shapley values.

    Parameters
    ----------
    client_results : list[TrainResult]
        All client results for this round.
    utility_fn : callable
        Maps a subset of client results to a scalar utility (e.g. -loss).
    num_samples : int
        Number of random permutations to sample.
    """
    n = len(client_results)
    shapley: dict[str, float] = {r.node_id: 0.0 for r in client_results}

    for _ in range(num_samples):
        perm = list(range(n))
        random.shuffle(perm)
        prev_util = utility_fn([])
        for idx in perm:
            subset = [client_results[perm[j]] for j in range(perm.index(idx) + 1)]
            cur_util = utility_fn(subset)
            shapley[client_results[idx].node_id] += (cur_util - prev_util) / num_samples
            prev_util = cur_util

    return shapley


@register_strategy("fed_shapley")
class FedShapley(FedAvg):
    """FedAvg with Shapley value computation for data valuation.

    After aggregation, ``self.shapley_values`` contains each client's
    estimated contribution for the current round.

    Parameters
    ----------
    shapley_samples : int
        Number of Monte Carlo permutations for Shapley estimation.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        shapley_samples: int = 50,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.shapley_samples = shapley_samples
        self.shapley_values: dict[str, float] = {}

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        # Utility function: negative average loss of the aggregated subset
        def utility(subset: list[TrainResult]) -> float:
            if not subset:
                return 0.0
            return -sum(r.metrics.get("loss", 0.0) for r in subset) / len(subset)

        self.shapley_values = _federated_shapley(
            client_results, utility, self.shapley_samples
        )

        return super().aggregate(global_params, client_results)
