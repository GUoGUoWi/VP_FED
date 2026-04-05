from __future__ import annotations

from typing import Any

import torch

from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("fedprox")
class FedProx(FedAvg):
    """Federated Proximal (Li et al., 2020).

    Extends FedAvg with a proximal regularization term that penalises
    client drift from the global model.  Aggregation is identical to
    FedAvg; the difference is the proximal term applied during local
    training via ``local_regularizer()``.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
        mu: float = 0.01,
    ) -> None:
        super().__init__(fraction_fit=fraction_fit, min_clients=min_clients)
        if mu < 0.0:
            raise ValueError("mu (proximal term weight) must be >= 0")
        self.mu = mu

    def local_regularizer(
        self,
        model: torch.nn.Module,
        global_params: dict[str, Any],
    ) -> torch.Tensor | None:
        """Return ``(mu / 2) * ||w - w_global||^2``."""
        if self.mu == 0.0:
            return None
        prox = torch.tensor(0.0, device=next(model.parameters()).device)
        for name, param in model.named_parameters():
            if name in global_params:
                prox = prox + ((param - global_params[name].to(param.device)) ** 2).sum()
        return (self.mu / 2.0) * prox
