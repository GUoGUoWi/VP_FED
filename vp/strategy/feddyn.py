"""FedDyn — Federated Learning based on Dynamic Regularization.

Reference: Acar et al., "Federated Learning Based on Dynamic
Regularization", ICLR 2021.

Each client k solves:
    min F_k(w) + (alpha/2)||w - w_global||^2 + <h_k, w>
After local training, h_k is updated:
    h_k <- h_k - alpha * (w_k - w_global)
Server averages client models and applies a gradient correction:
    w_global = avg(w_k) - (1/alpha) * h_avg
where h_avg = (1/n) * sum(h_k).

Key insight: h_k tracks the *cumulative* drift correction. The
local_regularizer provides the quadratic term; h_k is folded into
the aggregation step.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("feddyn")
class FedDyn(FedAvg):
    """Dynamic regularization for federated learning.

    Parameters
    ----------
    alpha : float
        Regularization strength. Controls the quadratic penalty
        pulling clients towards the global model.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        alpha: float = 0.01,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.alpha = alpha
        self._grad_accum: dict[str, torch.Tensor] = {}

    def local_regularizer(
        self,
        model: torch.nn.Module,
        global_params: dict[str, Any],
    ) -> torch.Tensor | None:
        """Quadratic penalty: (alpha/2) * ||w - w_global||^2."""
        if self.alpha == 0.0:
            return None
        reg = torch.tensor(0.0, device=next(model.parameters()).device)
        for name, param in model.named_parameters():
            if name in global_params:
                g = global_params[name].to(param.device)
                reg = reg + ((param - g) ** 2).sum()
        return (self.alpha / 2.0) * reg

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        n = len(client_results)

        # 1. Standard weighted average of client models
        avg_params = super().aggregate(global_params, client_results)

        # 2. Update gradient accumulator: h <- h - alpha * avg(w_k - w_global)
        for key in global_params:
            avg_delta = avg_params[key].float() - global_params[key].float()
            if key not in self._grad_accum:
                self._grad_accum[key] = torch.zeros_like(avg_delta)
            self._grad_accum[key] = self._grad_accum[key] - self.alpha * avg_delta

        # 3. Server correction: w = avg(w_k) - (1/alpha) * h
        #    Since h accumulates -alpha * delta each round, (1/alpha)*h
        #    is bounded and tracks the cumulative correction.
        new_params: dict[str, Any] = {}
        for key in avg_params:
            h = self._grad_accum.get(key, torch.zeros_like(avg_params[key]))
            new_params[key] = avg_params[key].float() - h / max(self.alpha, 1e-4)

        return new_params
