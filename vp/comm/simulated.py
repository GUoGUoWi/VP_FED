from __future__ import annotations

from collections import defaultdict
from typing import Any

from vp.comm.base import Communicator, measure_payload_bytes


class SimulatedCommunicator(Communicator):
    """In-process simulated communicator using dict queues (zero-copy)."""

    def __init__(self) -> None:
        super().__init__()
        self._mailboxes: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def send(self, from_id: str, to_id: str, payload: dict[str, Any]) -> None:
        nbytes = measure_payload_bytes(payload)
        self._stats[from_id]["bytes_sent"] += nbytes
        self._stats[from_id]["messages_sent"] += 1
        self._stats[to_id]["bytes_received"] += nbytes
        self._stats[to_id]["messages_received"] += 1

        message = {"from": from_id, "payload": payload}
        self._mailboxes[to_id].append(message)

    def receive(self, node_id: str) -> dict[str, Any]:
        queue = self._mailboxes[node_id]
        if not queue:
            raise RuntimeError(
                f"No messages available for node '{node_id}'"
            )
        return queue.pop(0)

    def broadcast(
        self, from_id: str, to_ids: list[str], payload: dict[str, Any]
    ) -> None:
        for to_id in to_ids:
            self.send(from_id, to_id, payload)

    def has_messages(self, node_id: str) -> bool:
        return len(self._mailboxes[node_id]) > 0

    def clear(self) -> None:
        self._mailboxes.clear()
