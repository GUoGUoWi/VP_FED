"""Ditto — Fair and Robust FL Through Personalization.

Reference: Li et al., "Ditto: Fair and Robust Federated Learning
Through Personalization", ICML 2021.

Each client maintains a personalized model v_k regularized towards
the global model w: min F_k(v_k) + (λ/2)||v_k - w||^2.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("ditto")
class Ditto(FedAvg):
    """Ditto personalization via L2 regularization to global model.

    Parameters
    ----------
    lam : float
        Regularization strength λ.  Higher = closer to global model.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        lam: float = 0.1,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        self.lam = lam

    def local_regularizer(
        self,
        model: torch.nn.Module,
        global_params: dict[str, Any],
    ) -> torch.Tensor | None:
        """Return (λ/2) * ||v - w||^2."""
        if self.lam == 0.0:
            return None
        reg = torch.tensor(0.0, device=next(model.parameters()).device)
        for name, param in model.named_parameters():
            if name in global_params:
                reg = reg + ((param - global_params[name].to(param.device)) ** 2).sum()
        return (self.lam / 2.0) * reg
