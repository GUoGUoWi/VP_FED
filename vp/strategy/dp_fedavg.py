"""DP-FedAvg — Differentially Private Federated Averaging.

Reference: McMahan et al., "Learning Differentially Private Recurrent
Language Models", ICLR 2018.

Adds per-client gradient clipping and calibrated Gaussian noise to
achieve (ε, δ)-differential privacy.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("dp_fedavg")
class DPFedAvg(FedAvg):
    """Differentially Private FedAvg.

    Parameters
    ----------
    clip_norm : float
        Per-client L2 clipping threshold S.
    noise_multiplier : float
        Noise multiplier z.  Noise σ = z * S / sqrt(n).
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        clip_norm: float = 1.0,
        noise_multiplier: float = 1.0,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.clip_norm = clip_norm
        self.noise_multiplier = noise_multiplier

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        n = len(client_results)

        # 1. Clip each client's update
        clipped: list[dict[str, torch.Tensor]] = []
        for r in client_results:
            delta = {
                k: r.parameters[k].float() - global_params[k].float()
                for k in global_params
            }
            # Flat clip
            flat = torch.cat([d.reshape(-1) for d in delta.values()])
            norm = flat.norm()
            clip_factor = min(1.0, self.clip_norm / (norm.item() + 1e-8))
            clipped.append({k: d * clip_factor for k, d in delta.items()})

        # 2. Average clipped deltas
        avg_delta: dict[str, torch.Tensor] = {}
        for key in global_params:
            avg_delta[key] = sum(c[key] for c in clipped) / n

        # 3. Add calibrated Gaussian noise
        sigma = self.noise_multiplier * self.clip_norm / (n ** 0.5)
        new_params: dict[str, Any] = {}
        for key in global_params:
            noise = torch.randn_like(avg_delta[key]) * sigma
            new_params[key] = global_params[key].float() + avg_delta[key] + noise

        return new_params
