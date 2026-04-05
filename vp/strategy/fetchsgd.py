"""FetchSGD — Communication-Efficient FL with Count Sketch compression.

Reference: Rothchild et al., "FetchSGD: Communication-Efficient Federated
Learning with Sketching", ICML 2020.

Uses Count Sketch for compression with server-side error feedback and momentum.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg

class CountSketch:
    """Simple Count Sketch data structure for gradient compression."""

    def __init__(self, d: int, num_rows: int = 5, num_cols: int = 1000, seed: int = 0) -> None:
        self.d = d
        self.num_rows = num_rows
        self.num_cols = num_cols
        gen = torch.Generator().manual_seed(seed)
        self.hash_indices = torch.randint(0, num_cols, (num_rows, d), generator=gen)
        self.hash_signs = torch.randint(0, 2, (num_rows, d), generator=gen) * 2 - 1  # ±1

    def sketch(self, x: torch.Tensor) -> torch.Tensor:
        """Compress vector x into a (num_rows, num_cols) sketch."""
        table = torch.zeros(self.num_rows, self.num_cols, device=x.device)
        x_flat = x.reshape(-1)[:self.d].float()
        for r in range(self.num_rows):
            signed = x_flat * self.hash_signs[r].to(x.device).float()
            table[r].scatter_add_(0, self.hash_indices[r].to(x.device), signed)
        return table

    def unsketch(self, table: torch.Tensor) -> torch.Tensor:
        """Approximate recovery from sketch."""
        estimates = torch.zeros(self.num_rows, self.d, device=table.device)
        for r in range(self.num_rows):
            gathered = table[r][self.hash_indices[r].to(table.device)]
            estimates[r] = gathered * self.hash_signs[r].to(table.device).float()
        return estimates.median(dim=0).values


def _top_k(x: torch.Tensor, k: int) -> torch.Tensor:
    """Keep only the top-k magnitude entries, zero out the rest."""
    if k >= x.numel():
        return x
    flat = x.reshape(-1)
    _, idx = flat.abs().topk(k)
    mask = torch.zeros_like(flat)
    mask[idx] = flat[idx]
    return mask.reshape(x.shape)


@register_strategy("fetchsgd")
class FetchSGD(FedAvg):
    """Count Sketch compression with server-side momentum and error feedback.

    Parameters
    ----------
    sketch_rows : int
        Number of rows in the Count Sketch.
    sketch_cols : int
        Number of columns in the Count Sketch.
    top_k : int
        Number of top-magnitude coordinates to keep after unsketching.
    momentum : float
        Server-side momentum coefficient.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        sketch_rows: int = 5,
        sketch_cols: int = 1000,
        top_k: int = 100,
        momentum: float = 0.9,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.sketch_rows = sketch_rows
        self.sketch_cols = sketch_cols
        self.top_k = top_k
        self.momentum = momentum
        self._sketches: dict[str, CountSketch] = {}
        self._momentum_buf: dict[str, torch.Tensor] = {}
        self._error_buf: dict[str, torch.Tensor] = {}

    def _get_sketch(self, key: str, d: int) -> CountSketch:
        if key not in self._sketches:
            self._sketches[key] = CountSketch(
                d, self.sketch_rows, self.sketch_cols
            )
        return self._sketches[key]

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        n = len(client_results)
        new_params: dict[str, Any] = {}

        for key in global_params:
            g_flat = global_params[key].float()
            d = g_flat.numel()
            cs = self._get_sketch(key, d)

            # Average client sketches
            avg_sketch = None
            for r in client_results:
                delta = r.parameters[key].float() - g_flat
                s = cs.sketch(delta.reshape(-1))
                avg_sketch = s if avg_sketch is None else avg_sketch + s
            avg_sketch = avg_sketch / n

            # Server momentum
            if key not in self._momentum_buf:
                self._momentum_buf[key] = torch.zeros_like(avg_sketch)
            self._momentum_buf[key] = (
                self.momentum * self._momentum_buf[key] + avg_sketch
            )

            # Error feedback
            if key not in self._error_buf:
                self._error_buf[key] = torch.zeros_like(avg_sketch)
            self._error_buf[key] = self._error_buf[key] + self._momentum_buf[key]

            # Unsketch + top-k
            recovered = cs.unsketch(self._error_buf[key])
            update = _top_k(recovered[:d], self.top_k)

            # Subtract applied update from error buffer
            self._error_buf[key] = self._error_buf[key] - cs.sketch(update)

            new_params[key] = g_flat + update.reshape(g_flat.shape)

        return new_params
