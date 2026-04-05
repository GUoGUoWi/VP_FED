"""BlindFL — Vertical FL without Peeking into Your Data.

Reference: Fu et al., "BlindFL: Vertical Federated Machine Learning
without Peeking into Your Data", SIGMOD 2022.

Uses homomorphic encryption (HE) to protect intermediate results
in VFL so that no party can infer another's raw features.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import RoundConfig, TrainResult
from vp.core.graph import FederatedGraph
from vp.strategy.base import Strategy, register_strategy


@register_strategy("blindfl")
class BlindFL(Strategy):
    """Privacy-preserving VFL with simulated HE protection.

    Parameters
    ----------
    noise_scale : float
        Scale of additive noise simulating HE masking.
    """

    def __init__(self, noise_scale: float = 0.01) -> None:
        self.noise_scale = noise_scale

    def configure_round(
        self, round_num: int, graph: FederatedGraph
    ) -> RoundConfig:
        clients = graph.get_clients()
        return RoundConfig(
            round_num=round_num,
            selected_clients=[c.node_id for c in clients],
        )

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        """Aggregate with simulated HE noise on intermediate results."""
        if not client_results:
            return global_params

        H_total = None
        for r in client_results:
            h = r.parameters.get("H")
            if h is not None:
                # Add HE-simulated noise
                noised = h.float() + self.noise_scale * torch.randn_like(h.float())
                H_total = noised if H_total is None else H_total + noised

        labels = None
        for r in client_results:
            if "labels" in r.parameters:
                labels = r.parameters["labels"]
                break

        result = dict(global_params)
        if H_total is not None:
            result["H_combined"] = H_total
        if labels is not None:
            result["labels"] = labels
        return result
