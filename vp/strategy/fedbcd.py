"""FedBCD — Block Coordinate Descent for Vertical FL.

Reference: Liu et al., "A Communication-Efficient Framework for
Distributed VFL", 2022.

Parties update their local model blocks in parallel using stale
intermediate results, reducing communication rounds.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import RoundConfig, TrainResult
from vp.core.graph import FederatedGraph
from vp.strategy.base import Strategy, register_strategy


@register_strategy("fedbcd")
class FedBCD(Strategy):
    """Block Coordinate Descent for VFL.

    Parameters
    ----------
    local_steps : int
        Number of local gradient steps (Q) before synchronisation.
    """

    def __init__(self, local_steps: int = 5) -> None:
        self.local_steps = local_steps

    def configure_round(
        self, round_num: int, graph: FederatedGraph
    ) -> RoundConfig:
        clients = graph.get_clients()
        return RoundConfig(
            round_num=round_num,
            selected_clients=[c.node_id for c in clients],
            extra={"local_steps": self.local_steps},
        )

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        """Aggregate intermediate representations from all parties.

        Each party sends H_k = X_k @ theta_k.  The active party (label
        holder) computes the combined H = sum(H_k) and returns gradients.
        """
        if not client_results:
            return global_params

        # Sum intermediate representations
        H_total = None
        for r in client_results:
            h = r.parameters.get("H")
            if h is not None:
                H_total = h.float() if H_total is None else H_total + h.float()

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
