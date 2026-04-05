from __future__ import annotations

import logging
import time
from typing import Any

from vp.callback.base import CallbackList, EarlyStoppingCallback
from vp.comm.base import Communicator
from vp.core.config import TrainResult
from vp.core.graph import FederatedGraph
from vp.privacy.base import PrivacyModule

logger = logging.getLogger("vp.runner")


class DecentralizedRunner:
    """Executes federated learning in a peer-to-peer topology (no central server).

    Each round proceeds as follows:

    1. Every peer trains locally.
    2. Every peer sends its updated parameters to its neighbours.
    3. Every peer receives parameters from its neighbours.
    4. Every peer aggregates the received parameters with its own
       (via ``PeerNode.aggregate_neighbors``).
    5. Every peer updates its local model to the aggregated parameters.
    6. Round-end callbacks are invoked with aggregated metrics.
    """

    def __init__(
        self,
        graph: FederatedGraph,
        comm: Communicator,
        num_rounds: int = 100,
        callbacks: CallbackList | None = None,
        privacy: PrivacyModule | None = None,
    ) -> None:
        self.graph = graph
        self.comm = comm
        self.num_rounds = num_rounds
        self.callbacks = callbacks or CallbackList()
        self.privacy = privacy

        self.peers = graph.get_peers()
        if not self.peers:
            raise ValueError(
                "DecentralizedRunner requires at least one PeerNode in the graph"
            )

    # ── Main training loop ────────────────────────────────────────────

    def run(self) -> dict[str, Any]:
        """Run the full decentralised training loop. Returns metrics history."""
        history: list[dict[str, Any]] = []
        self.callbacks.on_train_begin()

        for round_num in range(self.num_rounds):
            self.callbacks.on_round_begin(round_num)
            self.comm.reset_stats()
            t_round_start = time.perf_counter()

            # 1. Each peer trains locally
            peer_results: dict[str, TrainResult] = {}
            for peer in self.peers:
                result = peer.train(round_num)
                result.node_id = peer.node_id

                # Optional: apply privacy processing before sharing
                if self.privacy is not None:
                    result.parameters = self.privacy.on_before_upload(
                        result.parameters
                    )

                peer_results[peer.node_id] = result

            # 2. Each peer sends parameters to its neighbours
            t_comm_start = time.perf_counter()
            for peer in self.peers:
                neighbors = self.graph.get_neighbors(peer.node_id)
                neighbor_ids = [n.node_id for n in neighbors]
                self.comm.broadcast(
                    peer.node_id,
                    neighbor_ids,
                    {"parameters": peer_results[peer.node_id].parameters},
                )

            # 3 & 4. Each peer receives neighbour parameters and aggregates
            self.callbacks.on_aggregate_begin(round_num)

            for peer in self.peers:
                neighbors = self.graph.get_neighbors(peer.node_id)
                num_neighbors = len(neighbors)

                if num_neighbors == 0:
                    # Isolated peer: just keep its own trained parameters
                    peer.set_parameters(peer_results[peer.node_id].parameters)
                    continue

                # Receive parameters from all neighbours
                neighbor_params: list[dict[str, Any]] = []
                for _ in range(num_neighbors):
                    msg = self.comm.receive(peer.node_id)
                    neighbor_params.append(msg["payload"]["parameters"])

                # 4. Aggregate using the peer's strategy
                aggregated = peer.aggregate_neighbors(neighbor_params)

                # Optional: apply privacy processing after aggregation
                if self.privacy is not None:
                    aggregated = self.privacy.on_after_aggregate(aggregated)

                # 5. Update the peer's model parameters
                peer.set_parameters(aggregated)

            t_comm_end = time.perf_counter()
            self.callbacks.on_aggregate_end(round_num)

            t_round_end = time.perf_counter()

            # 6. Collect round metrics
            comm_stats = self.comm.get_round_stats()
            round_metrics: dict[str, Any] = {"round": round_num}
            avg_loss = 0.0
            total_samples = 0
            for result in peer_results.values():
                if "loss" in result.metrics:
                    avg_loss += result.metrics["loss"] * result.num_samples
                total_samples += result.num_samples
            if total_samples > 0:
                round_metrics["loss"] = avg_loss / total_samples
            round_metrics["num_peers"] = len(self.peers)
            round_metrics["total_samples"] = total_samples

            # Communication statistics
            round_metrics["comm_bytes_total"] = comm_stats["bytes_sent"]
            round_metrics["comm_time_exchange_s"] = t_comm_end - t_comm_start
            round_metrics["comm_time_s"] = t_round_end - t_round_start

            history.append(round_metrics)

            self.callbacks.on_round_end(round_num, metrics=round_metrics, global_params=self.peers[0].get_parameters())
            logger.info(
                f"Round {round_num}/{self.num_rounds - 1} completed | "
                + " | ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in round_metrics.items()
                    if k != "round"
                )
            )

            # Check early stopping
            for cb in self.callbacks.callbacks:
                if isinstance(cb, EarlyStoppingCallback) and cb.should_stop:
                    logger.info("Training stopped early")
                    self.callbacks.on_train_end()
                    return {"history": history}

        self.callbacks.on_train_end()
        return {"history": history}
