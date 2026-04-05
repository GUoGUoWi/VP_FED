from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any

import torch


def measure_payload_bytes(payload: dict[str, Any]) -> int:
    """Recursively measure the total byte size of all tensors in *payload*."""
    total = 0
    for v in payload.values():
        if isinstance(v, torch.Tensor):
            total += v.nelement() * v.element_size()
        elif isinstance(v, dict):
            total += measure_payload_bytes(v)
        elif isinstance(v, (list, tuple)):
            for item in v:
                if isinstance(item, torch.Tensor):
                    total += item.nelement() * item.element_size()
                elif isinstance(item, dict):
                    total += measure_payload_bytes(item)
    return total


class Communicator(ABC):
    """Abstract base class for federated communication backends."""

    def __init__(self) -> None:
        self._stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "bytes_sent": 0,
                "bytes_received": 0,
                "messages_sent": 0,
                "messages_received": 0,
            }
        )

    @abstractmethod
    def send(self, from_id: str, to_id: str, payload: dict[str, Any]) -> None:
        """Send a payload from one node to another."""

    @abstractmethod
    def receive(self, node_id: str) -> dict[str, Any]:
        """Receive the next payload destined for *node_id*. Blocks if needed."""

    @abstractmethod
    def broadcast(
        self, from_id: str, to_ids: list[str], payload: dict[str, Any]
    ) -> None:
        """Broadcast a payload from one node to multiple recipients."""

    def receive_all(self, node_id: str, count: int) -> list[dict[str, Any]]:
        """Convenience: receive *count* messages for *node_id*."""
        return [self.receive(node_id) for _ in range(count)]

    def get_round_stats(self) -> dict[str, Any]:
        """Return a summary of communication statistics since last reset."""
        total_sent = sum(s["bytes_sent"] for s in self._stats.values())
        total_received = sum(s["bytes_received"] for s in self._stats.values())
        total_messages_sent = sum(s["messages_sent"] for s in self._stats.values())
        total_messages_received = sum(
            s["messages_received"] for s in self._stats.values()
        )
        return {
            "bytes_sent": total_sent,
            "bytes_received": total_received,
            "messages_sent": total_messages_sent,
            "messages_received": total_messages_received,
            "per_node": dict(self._stats),
        }

    def reset_stats(self) -> None:
        """Reset all communication statistics."""
        self._stats.clear()
