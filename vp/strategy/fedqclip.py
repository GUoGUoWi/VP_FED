"""FedQClip — Accelerating Federated Learning via Quantized Clipped SGD.

Reference: Qu et al., "FedQClip: Accelerating Federated Learning via
Quantized Clipped SGD", IEEE TC, Vol. 74 No. 2, Feb 2025.

Core ideas:
1. Clients compute local updates and *quantize* them (stochastic uniform
   quantization to b bits) before uploading — reducing communication cost.
2. Clipped SGD: the effective step size is inversely proportional to the
   L2 norm of the gradient, preventing large updates from destabilising
   training.  Clipping can be applied locally (per-client) and/or globally
   (server-side after aggregation).
3. The combination of quantization + clipping achieves O(1/√T) convergence
   even under non-IID data, mitigating the degradation caused by
   compression errors.

This module provides:
- ``FedQClipStrategy``: strategy with quantized + clipped aggregation.
- ``stochastic_quantize`` / ``dequantize``: quantization utilities.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import RoundConfig, TrainResult
from vp.core.graph import FederatedGraph
from vp.strategy.base import Strategy, register_strategy
from vp.strategy.fedavg import FedAvg

def stochastic_quantize(
    tensor: torch.Tensor, bits: int = 8
) -> tuple[torch.Tensor, float, float]:
    """Stochastic uniform quantization to *bits* levels.

    Returns (quantized_int_tensor, min_val, scale) so that the original
    can be approximately recovered via ``dequantize``.
    """
    num_levels = 2 ** bits - 1
    t = tensor.float()
    min_val = t.min().item()
    max_val = t.max().item()
    scale = (max_val - min_val) / num_levels if max_val != min_val else 1.0

    # Normalise to [0, num_levels]
    normalised = (t - min_val) / scale
    # Stochastic rounding
    floored = normalised.floor()
    prob = normalised - floored
    quantized = floored + (torch.rand_like(prob) < prob).float()
    quantized = quantized.clamp(0, num_levels)

    return quantized.to(torch.int16), min_val, scale


def dequantize(
    quantized: torch.Tensor, min_val: float, scale: float
) -> torch.Tensor:
    """Recover a float tensor from quantized representation."""
    return quantized.float() * scale + min_val


def clip_by_norm(tensor: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Clip tensor so that its L2 norm does not exceed *max_norm*."""
    norm = torch.norm(tensor.float())
    if norm > max_norm:
        return tensor * (max_norm / norm)
    return tensor


@register_strategy("fedqclip")
class FedQClip(FedAvg):
    """Quantized Clipped SGD for communication-efficient FL.

    Parameters
    ----------
    fraction_fit : float
        Fraction of clients per round.
    min_clients : int
        Minimum clients per round.
    bits : int
        Quantization bit-width (e.g. 4, 8, 16).
    clip_norm : float
        Maximum L2 norm for gradient clipping.
    server_lr : float
        Server-side learning rate (η).  If 1.0, equivalent to standard
        averaging with clipping.
    local_clip : bool
        Whether to apply clipping on client updates before quantization.
    global_clip : bool
        Whether to apply clipping on the aggregated update.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        bits: int = 8,
        clip_norm: float = 1.0,
        server_lr: float = 1.0,
        local_clip: bool = True,
        global_clip: bool = True,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.bits = bits
        self.clip_norm = clip_norm
        self.server_lr = server_lr
        self.local_clip = local_clip
        self.global_clip = global_clip

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        total_samples = sum(r.num_samples for r in client_results) or len(client_results)

        # 1. Compute per-client deltas, apply local clip + quantize
        client_deltas: list[dict[str, torch.Tensor]] = []
        weights: list[float] = []

        for r in client_results:
            delta: dict[str, torch.Tensor] = {}
            for key in global_params:
                d = r.parameters[key].float() - global_params[key].float()
                if self.local_clip:
                    d = clip_by_norm(d, self.clip_norm)
                # Quantize
                q, min_val, scale = stochastic_quantize(d, self.bits)
                d = dequantize(q, min_val, scale)
                delta[key] = d
            client_deltas.append(delta)
            weights.append(r.num_samples / total_samples)

        # 2. Weighted average of deltas
        agg_delta: dict[str, torch.Tensor] = {}
        for key in global_params:
            agg_delta[key] = sum(
                client_deltas[i][key] * weights[i]
                for i in range(len(client_deltas))
            )

        # 3. Global clip
        if self.global_clip:
            for key in agg_delta:
                agg_delta[key] = clip_by_norm(agg_delta[key], self.clip_norm)

        # 4. Clipped SGD update: adaptive step size ∝ 1/||Δ||
        new_params: dict[str, Any] = {}
        for key in global_params:
            delta_norm = torch.norm(agg_delta[key].float()) + 1e-8
            adaptive_lr = self.server_lr / delta_norm
            # Cap adaptive lr to avoid explosion when delta is tiny
            adaptive_lr = min(adaptive_lr.item(), self.server_lr * 10)
            new_params[key] = global_params[key].float() + adaptive_lr * agg_delta[key]

        return new_params
