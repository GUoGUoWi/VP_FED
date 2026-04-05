from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from vp.core.config import RoundConfig, TrainResult
    from vp.core.graph import FederatedGraph

# ── Strategy registry ─────────────────────────────────────────────────

_STRATEGY_REGISTRY: dict[str, type[Strategy]] = {}


def register_strategy(name: str):
    """Class decorator that registers a Strategy under *name*."""

    def decorator(cls: type[Strategy]) -> type[Strategy]:
        _STRATEGY_REGISTRY[name.lower()] = cls
        return cls

    return decorator


def get_strategy(name: str, **kwargs: Any) -> Strategy:
    """Instantiate a registered strategy by name."""
    key = name.lower()
    if key not in _STRATEGY_REGISTRY:
        available = ", ".join(sorted(_STRATEGY_REGISTRY))
        raise KeyError(f"Unknown strategy '{name}'. Available: {available}")
    return _STRATEGY_REGISTRY[key](**kwargs)


def list_strategies() -> list[str]:
    """Return sorted list of registered strategy names."""
    return sorted(_STRATEGY_REGISTRY)


# ── Base class ─────────────────────────────────────────────────────────


class Strategy(ABC):
    """Abstract base class for federated aggregation strategies."""

    @abstractmethod
    def configure_round(
        self, round_num: int, graph: FederatedGraph
    ) -> RoundConfig:
        """Select participating clients and configure hyperparameters for this round."""

    @abstractmethod
    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        """Aggregate client results and return new global parameters."""

    def local_regularizer(
        self,
        model: torch.nn.Module,
        global_params: dict[str, Any],
    ) -> torch.Tensor | None:
        """Optional regularization term added to the local loss.

        Return a scalar tensor to be added to the loss, or ``None``
        (default) for no regularization.
        """
        return None
