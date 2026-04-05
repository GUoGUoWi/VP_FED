"""SignSGD — Sign-based gradient compression with majority vote.

Reference: Bernstein et al., "signSGD: Compressed Optimisation for
Non-Convex Problems", ICML 2018.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("signsgd")
class SignSGD(FedAvg):
    """Sign-based compression with majority vote aggregation.

    Clients send only the sign of their update (1-bit per parameter).
    Server aggregates via majority vote and applies a fixed step.

    Parameters
    ----------
    server_lr : float
        Server-side step size applied to the majority-vote direction.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        server_lr: float = 0.01,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.server_lr = server_lr

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        new_params: dict[str, Any] = {}
        for key in global_params:
            # Compute delta signs from each client
            signs = torch.stack([
                (r.parameters[key].float() - global_params[key].float()).sign()
                for r in client_results
            ])
            # Majority vote
            majority = signs.sum(dim=0).sign()
            new_params[key] = global_params[key].float() + self.server_lr * majority

        return new_params
