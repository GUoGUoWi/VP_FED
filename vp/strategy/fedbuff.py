"""FedBuff — Federated Learning with Buffered Asynchronous Aggregation.

Reference: Nguyen et al., "Federated Learning with Buffered Asynchronous
Aggregation", AISTATS 2022.

Server buffers K client updates before applying a single aggregation step.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("fedbuff")
class FedBuff(FedAvg):
    """Buffered asynchronous aggregation.

    Parameters
    ----------
    buffer_size : int
        Number of client updates (K) to buffer before aggregating.
    server_lr : float
        Server-side learning rate.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        buffer_size: int = 10,
        server_lr: float = 1.0,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.buffer_size = buffer_size
        self.server_lr = server_lr
        self._buffer: list[TrainResult] = []

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        self._buffer.extend(client_results)

        if len(self._buffer) < self.buffer_size:
            return global_params  # not enough yet

        # Take first K from buffer
        batch = self._buffer[: self.buffer_size]
        self._buffer = self._buffer[self.buffer_size :]

        n = len(batch)
        new_params: dict[str, Any] = {}
        for key in global_params:
            delta = torch.zeros_like(global_params[key], dtype=torch.float)
            for r in batch:
                delta += (r.parameters[key].float() - global_params[key].float()) / n
            new_params[key] = global_params[key].float() + self.server_lr * delta

        return new_params
