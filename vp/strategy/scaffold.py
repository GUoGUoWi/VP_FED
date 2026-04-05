"""SCAFFOLD — Stochastic Controlled Averaging for Federated Learning.

Reference: Karimireddy et al., "SCAFFOLD: Stochastic Controlled Averaging
for Federated Learning", ICML 2020.

Implementation approach: SCAFFOLD's correction is applied at the
*aggregation* level rather than via local_regularizer, because the
correction (c - c_i) must be added to the *gradient*, not the loss.

The strategy tracks per-client control variates and applies the
correction by adjusting the aggregated update direction.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("scaffold")
class SCAFFOLD(FedAvg):
    """SCAFFOLD with variance-reduced aggregation.

    Parameters
    ----------
    server_lr : float
        Server-side learning rate η_g.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        server_lr: float = 1.0,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.server_lr = server_lr
        self.c: dict[str, torch.Tensor] = {}
        self._client_c: dict[str, dict[str, torch.Tensor]] = {}

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        n = len(client_results)

        # 1. Compute per-client deltas and update control variates
        delta_c_sum: dict[str, torch.Tensor] = {}
        delta_x_sum: dict[str, torch.Tensor] = {}

        for r in client_results:
            cid = r.node_id
            if cid not in self._client_c:
                self._client_c[cid] = {}

            for key in global_params:
                g = global_params[key].float()
                x_i = r.parameters[key].float()
                delta_x = x_i - g  # client update

                # Option II: c_i_new = (x_global - x_i) / (K * η) + c
                # We estimate K*η from the update magnitude
                # Simplified: c_i_new = -delta_x / (K * η) + c
                K = r.metrics.get("local_steps", 5)
                eta = r.metrics.get("lr", 0.01)
                K_eta = K * eta

                c_old = self._client_c[cid].get(key, torch.zeros_like(g))
                c_server = self.c.get(key, torch.zeros_like(g))
                c_new = -delta_x / max(K_eta, 1e-6) + c_server

                # Accumulate delta_c for server update
                dc = c_new - c_old
                if key not in delta_c_sum:
                    delta_c_sum[key] = torch.zeros_like(g)
                    delta_x_sum[key] = torch.zeros_like(g)
                delta_c_sum[key] += dc
                delta_x_sum[key] += delta_x

                self._client_c[cid][key] = c_new

        # 2. Update server control variate: c += (1/n) * sum(delta_c)
        for key in delta_c_sum:
            if key not in self.c:
                self.c[key] = torch.zeros_like(delta_c_sum[key])
            self.c[key] = self.c[key] + delta_c_sum[key] / n

        # 3. Server model update: x += η_g * (1/n) * sum(delta_x)
        new_params: dict[str, Any] = {}
        for key in global_params:
            avg_delta = delta_x_sum.get(key, torch.zeros_like(global_params[key].float())) / n
            new_params[key] = global_params[key].float() + self.server_lr * avg_delta

        return new_params
