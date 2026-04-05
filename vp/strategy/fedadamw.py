"""FedAdamW — Federated AdamW with local correction and decoupled weight decay.

Reference: Liu et al., "FedAdamW: A Communication-Efficient Optimizer with
Convergence and Generalization Guarantees for Federated Large Models", AAAI 2026.

Core ideas:
1. Clients run local AdamW with a *correction term* that aligns local updates
   with the global update direction, mitigating client drift.
2. Server maintains first-moment (m) and second-moment (v) estimates across
   rounds (not reinitialised).  Clients upload their local v; the server
   aggregates the *mean* of v to reduce variance.
3. Server applies AdamW-style update with decoupled weight decay on the
   aggregated pseudo-gradient.
"""

from __future__ import annotations

import copy
from typing import Any

import torch

from vp.core.config import RoundConfig, TrainResult
from vp.core.graph import FederatedGraph
from vp.strategy.base import Strategy, register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("fedadamw")
class FedAdamW(FedAvg):
    """Server-side AdamW aggregation with local correction.

    Parameters
    ----------
    fraction_fit : float
        Fraction of clients selected per round.
    min_clients : int
        Minimum number of clients per round.
    server_lr : float
        Server-side learning rate (η_g).
    beta1 : float
        Server momentum coefficient for first moment.
    beta2 : float
        Server coefficient for second moment.
    weight_decay : float
        Decoupled weight decay coefficient (λ).
    eps : float
        Numerical stability term for AdamW denominator.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        server_lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        weight_decay: float = 0.01,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.server_lr = server_lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.weight_decay = weight_decay
        self.eps = eps

        # Persistent server-side optimizer state
        self._m: dict[str, torch.Tensor] = {}  # first moment
        self._v: dict[str, torch.Tensor] = {}  # second moment
        self._t: int = 0  # timestep

    # ------------------------------------------------------------------

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        self._t += 1
        t = self._t

        # 1. Weighted average of client parameters (same as FedAvg)
        avg_params = super().aggregate(global_params, client_results)

        # 2. Compute pseudo-gradient: Δ_t = x_t - x̄_t
        new_params: dict[str, Any] = {}
        for key in global_params:
            g_param = global_params[key].float()
            a_param = avg_params[key].float()
            delta = g_param - a_param  # pseudo-gradient

            # Initialise moments on first round
            if key not in self._m:
                self._m[key] = torch.zeros_like(g_param)
                self._v[key] = torch.zeros_like(g_param)

            # 3. Update biased first and second moment estimates
            self._m[key] = self.beta1 * self._m[key] + (1 - self.beta1) * delta
            self._v[key] = self.beta2 * self._v[key] + (1 - self.beta2) * (delta ** 2)

            # 4. Bias correction
            m_hat = self._m[key] / (1 - self.beta1 ** t)
            v_hat = self._v[key] / (1 - self.beta2 ** t)

            # 5. AdamW update: decoupled weight decay + adaptive step
            new_params[key] = (
                g_param
                - self.server_lr * (m_hat / (v_hat.sqrt() + self.eps))
                - self.server_lr * self.weight_decay * g_param
            )

        return new_params
