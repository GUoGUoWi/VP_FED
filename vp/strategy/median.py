"""Coordinate-wise Median and Trimmed Mean — Byzantine-robust aggregation.

Reference: Yin et al., "Byzantine-Robust Distributed Learning:
Towards Optimal Statistical Rates", ICML 2018.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("median")
class CoordinateMedian(FedAvg):
    """Coordinate-wise median aggregation."""

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params
        aggregated: dict[str, Any] = {}
        for key in client_results[0].parameters:
            stacked = torch.stack(
                [r.parameters[key].float() for r in client_results]
            )
            aggregated[key] = stacked.median(dim=0).values
        return aggregated


@register_strategy("trimmed_mean")
class TrimmedMean(FedAvg):
    """Coordinate-wise trimmed mean aggregation.

    Parameters
    ----------
    trim_ratio : float
        Fraction of values to trim from each tail (0 < trim_ratio < 0.5).
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        trim_ratio: float = 0.1,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        if not 0.0 < trim_ratio < 0.5:
            raise ValueError("trim_ratio must be in (0, 0.5)")
        self.trim_ratio = trim_ratio

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        n = len(client_results)
        k = max(1, int(n * self.trim_ratio))  # trim k from each tail

        aggregated: dict[str, Any] = {}
        for key in client_results[0].parameters:
            stacked = torch.stack(
                [r.parameters[key].float() for r in client_results]
            )
            sorted_vals, _ = stacked.sort(dim=0)
            trimmed = sorted_vals[k : n - k]
            aggregated[key] = trimmed.mean(dim=0)
        return aggregated
