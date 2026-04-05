"""FedOpt — Adaptive Federated Optimization (FedAdam, FedYogi, FedAdagrad).

Reference: Reddi et al., "Adaptive Federated Optimization", ICLR 2021.

Server-side adaptive optimizers applied to the pseudo-gradient
Δ_t = (1/|S|) Σ (x_i - x_global).
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


class _FedOptBase(FedAvg):
    """Base class for FedOpt family."""

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        server_lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.99,
        eps: float = 1e-3,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.server_lr = server_lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._m: dict[str, torch.Tensor] = {}
        self._v: dict[str, torch.Tensor] = {}

    def _update_v(self, v: torch.Tensor, delta_sq: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        # Pseudo-gradient: negative average delta
        avg = super().aggregate(global_params, client_results)
        new_params: dict[str, Any] = {}

        for key in global_params:
            delta = avg[key].float() - global_params[key].float()

            if key not in self._m:
                self._m[key] = torch.zeros_like(delta)
                self._v[key] = torch.zeros_like(delta)

            self._m[key] = self.beta1 * self._m[key] + (1 - self.beta1) * delta
            self._v[key] = self._update_v(self._v[key], delta ** 2)

            new_params[key] = (
                global_params[key].float()
                + self.server_lr * self._m[key] / (self._v[key].sqrt() + self.eps)
            )
        return new_params


@register_strategy("fedadam")
class FedAdam(_FedOptBase):
    """Server-side Adam optimizer (exponential moving average of v)."""

    def _update_v(self, v: torch.Tensor, delta_sq: torch.Tensor) -> torch.Tensor:
        return self.beta2 * v + (1 - self.beta2) * delta_sq


@register_strategy("fedyogi")
class FedYogi(_FedOptBase):
    """Server-side Yogi optimizer (sign-based v update)."""

    def _update_v(self, v: torch.Tensor, delta_sq: torch.Tensor) -> torch.Tensor:
        return v - (1 - self.beta2) * (v - delta_sq).sign() * delta_sq


@register_strategy("fedadagrad")
class FedAdagrad(_FedOptBase):
    """Server-side Adagrad optimizer (cumulative v)."""

    def _update_v(self, v: torch.Tensor, delta_sq: torch.Tensor) -> torch.Tensor:
        return v + delta_sq
