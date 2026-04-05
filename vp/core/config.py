from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class NodeConfig:
    """JSON-serializable node configuration for visual platform integration."""

    node_id: str
    role: str  # "server" | "client" | "peer"
    trainer_config: dict[str, Any] = field(default_factory=dict)
    data_config: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "role": self.role,
            "trainer_config": self.trainer_config,
            "data_config": self.data_config,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NodeConfig:
        return cls(
            node_id=data["node_id"],
            role=data["role"],
            trainer_config=data.get("trainer_config", {}),
            data_config=data.get("data_config", {}),
            extra=data.get("extra", {}),
        )


@dataclass
class TrainResult:
    """Result returned by a client after local training."""

    node_id: str
    parameters: dict[str, Any]  # str -> Tensor
    num_samples: int
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class EvalResult:
    """Result returned after evaluation."""

    node_id: str
    loss: float
    metrics: dict[str, float] = field(default_factory=dict)
    num_samples: int = 0


@dataclass
class RoundConfig:
    """Configuration for a single federated round."""

    round_num: int
    selected_clients: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VPConfig:
    """Global framework configuration."""

    num_rounds: int = 100
    log_level: str = "INFO"
    seed: int | None = None
    device: str = "cpu"
    extra: dict[str, Any] = field(default_factory=dict)
