from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from vp.core.config import NodeConfig, TrainResult

if TYPE_CHECKING:
    from torch import Tensor

    from vp.strategy.base import Strategy
    from vp.trainer.base import Trainer


class Node(ABC):
    """Abstract base class for all federated learning nodes."""

    def __init__(self, config: NodeConfig) -> None:
        self.config = config

    @property
    def node_id(self) -> str:
        return self.config.node_id

    @property
    def role(self) -> str:
        return self.config.role

    @abstractmethod
    def get_parameters(self) -> dict[str, Any]:
        """Return current model parameters."""

    @abstractmethod
    def set_parameters(self, params: dict[str, Any]) -> None:
        """Set model parameters."""


class ClientNode(Node):
    """Client node that performs local training."""

    def __init__(
        self,
        node_id: str,
        trainer: Trainer,
        **extra: Any,
    ) -> None:
        config = NodeConfig(node_id=node_id, role="client", extra=extra)
        super().__init__(config)
        self.trainer = trainer

    def get_parameters(self) -> dict[str, Any]:
        return self.trainer.get_parameters()

    def set_parameters(self, params: dict[str, Any]) -> None:
        self.trainer.set_parameters(params)

    def train(self, round_num: int, global_params: dict[str, Any] | None = None) -> TrainResult:
        """Run local training and return the result.

        Parameters
        ----------
        round_num:
            Current federated round number.
        global_params:
            Global model parameters to sync before training.  If ``None``,
            uses the current local parameters (for backwards compatibility).
        """
        params = global_params if global_params is not None else self.get_parameters()
        return self.trainer.train(global_params=params, round_num=round_num)


class ServerNode(Node):
    """Server node that coordinates aggregation."""

    def __init__(
        self,
        node_id: str,
        strategy: Strategy,
        **extra: Any,
    ) -> None:
        config = NodeConfig(node_id=node_id, role="server", extra=extra)
        super().__init__(config)
        self.strategy = strategy
        self._parameters: dict[str, Any] = {}

    def get_parameters(self) -> dict[str, Any]:
        return self._parameters

    def set_parameters(self, params: dict[str, Any]) -> None:
        self._parameters = params

    def aggregate(self, results: list[TrainResult]) -> dict[str, Any]:
        """Aggregate client results using the configured strategy."""
        return self.strategy.aggregate(self._parameters, results)


class PeerNode(ClientNode):
    """Decentralized peer node that both trains and aggregates neighbor parameters."""

    def __init__(
        self,
        node_id: str,
        trainer: Trainer,
        strategy: Strategy | None = None,
        **extra: Any,
    ) -> None:
        super().__init__(node_id=node_id, trainer=trainer, **extra)
        self.config.role = "peer"
        self.strategy = strategy

    def aggregate_neighbors(
        self, neighbor_params: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Aggregate parameters from neighboring peers."""
        if self.strategy is not None:
            dummy_results = [
                TrainResult(node_id="", parameters=p, num_samples=1)
                for p in neighbor_params
            ]
            return self.strategy.aggregate(self.get_parameters(), dummy_results)
        # Default: simple averaging including self
        import torch

        own = self.get_parameters()
        all_params = [own] + neighbor_params
        averaged: dict[str, Any] = {}
        for key in own:
            stacked = torch.stack([p[key] for p in all_params])
            averaged[key] = stacked.mean(dim=0)
        return averaged
