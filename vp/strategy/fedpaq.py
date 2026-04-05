"""FedPAQ — Communication-Efficient FL with Periodic Averaging and Quantization.

Reference: Reisizadeh et al., "FedPAQ: A Communication-Efficient Federated
Learning Method with Periodic Averaging and Quantization", AISTATS 2020.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg
from vp.strategy.fedqclip import stochastic_quantize, dequantize


@register_strategy("fedpaq")
class FedPAQ(FedAvg):
    """Periodic Averaging with Quantization.

    Clients quantize their update delta to *bits* levels before uploading.
    Server averages the dequantized deltas.

    Parameters
    ----------
    bits : int
        Quantization bit-width.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        bits: int = 8,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.bits = bits

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        total = sum(r.num_samples for r in client_results) or len(client_results)

        aggregated: dict[str, Any] = {}
        for key in global_params:
            agg = torch.zeros_like(global_params[key], dtype=torch.float)
            for r in client_results:
                delta = r.parameters[key].float() - global_params[key].float()
                q, mn, sc = stochastic_quantize(delta, self.bits)
                agg += dequantize(q, mn, sc) * (r.num_samples / total)
            aggregated[key] = global_params[key].float() + agg

        return aggregated
