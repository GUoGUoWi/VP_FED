from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from vp.core.config import EvalResult, TrainResult


class Trainer(ABC):
    """Abstract base class for local training logic."""

    @abstractmethod
    def setup(self, model: Any, data_loader: Any, **kwargs: Any) -> None:
        """Initialize the trainer with a model and data."""

    @abstractmethod
    def train(self, global_params: dict[str, Any], round_num: int) -> TrainResult:
        """Run local training starting from *global_params*."""

    @abstractmethod
    def evaluate(self, params: dict[str, Any]) -> EvalResult:
        """Evaluate the model with given parameters."""

    @abstractmethod
    def get_parameters(self, trainable_only: bool = True) -> dict[str, Any]:
        """Return model parameters (state dict)."""

    @abstractmethod
    def set_parameters(self, params: dict[str, Any]) -> None:
        """Load parameters into the model."""
