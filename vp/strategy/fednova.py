"""FedNova — Tackling Objective Inconsistency via Normalized Averaging.

Reference: Wang et al., "Tackling the Objective Inconsistency Problem in
Heterogeneous Federated Optimization", NeurIPS 2020.

Normalizes client updates by their number of local steps to handle
heterogeneous local computation.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("fednova")
class FedNova(FedAvg):
    """Normalized averaging that corrects for heterogeneous local steps.

    Each client's update is divided by its number of local steps (τ_i)
    before aggregation, then scaled by the effective τ_eff.
    """

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        total_samples = sum(r.num_samples for r in client_results) or len(client_results)

        # Infer local steps from metrics if available, else assume 1
        taus = []
        for r in client_results:
            tau = r.metrics.get("local_steps", 1)
            taus.append(tau)

        # Effective tau = weighted sum of taus
        tau_eff = sum(
            (r.num_samples / total_samples) * tau
            for r, tau in zip(client_results, taus)
        )

        new_params: dict[str, Any] = {}
        for key in global_params:
            # Normalized gradient: d_i = (x_global - x_i) / tau_i
            agg_d = torch.zeros_like(global_params[key], dtype=torch.float)
            for r, tau in zip(client_results, taus):
                w = r.num_samples / total_samples
                delta = r.parameters[key].float() - global_params[key].float()
                d_i = delta / max(tau, 1)
                agg_d += w * d_i

            new_params[key] = global_params[key].float() + tau_eff * agg_d

        return new_params
