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


class CentralizedRunner:
    """Executes federated learning in a star topology (server + clients)."""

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

        self.server = graph.get_server()
        if self.server is None:
            raise ValueError("CentralizedRunner requires a ServerNode in the graph")

    def run(self) -> dict[str, Any]:
        """Run the full federated training loop. Returns aggregated metrics history."""
        history: list[dict[str, Any]] = []

        # Initialize server with parameters from the first client if empty
        if not self.server.get_parameters():
            clients = self.graph.get_clients()
            if clients:
                init_params = clients[0].get_parameters()
                self.server.set_parameters(init_params)
                logger.info("Server initialized with parameters from '%s'", clients[0].node_id)

        self.callbacks.on_train_begin()

        for round_num in range(self.num_rounds):
            self.callbacks.on_round_begin(round_num)
            self.comm.reset_stats()
            t_round_start = time.perf_counter()

            # 1. Configure round: select clients
            round_config = self.server.strategy.configure_round(
                round_num, self.graph
            )
            selected_ids = round_config.selected_clients

            # 2. Get global parameters
            global_params = self.server.get_parameters()

            # 3. Broadcast global parameters to selected clients (downlink)
            t_down_start = time.perf_counter()
            self.comm.broadcast(
                self.server.node_id,
                selected_ids,
                {"parameters": global_params},
            )
            t_down_end = time.perf_counter()
            comm_stats_down = self.comm.get_round_stats()
            comm_bytes_down = comm_stats_down["bytes_sent"]

            # Reset stats before uplink phase
            self.comm.reset_stats()

            # 4. Each selected client trains locally
            t_up_start = time.perf_counter()
            client_results: list[TrainResult] = []
            for client_id in selected_ids:
                client_node = self.graph.nodes[client_id]
                msg = self.comm.receive(client_id)
                params = msg["payload"]["parameters"]

                result = client_node.train(round_num, global_params=params)
                result.node_id = client_id

                # 5. Optional: privacy processing before upload
                if self.privacy is not None:
                    result.parameters = self.privacy.on_before_upload(
                        result.parameters
                    )

                # Upload local update to server
                self.comm.send(
                    client_id,
                    self.server.node_id,
                    {"parameters": result.parameters},
                )

                client_results.append(result)
            t_up_end = time.perf_counter()
            comm_stats_up = self.comm.get_round_stats()
            comm_bytes_up = comm_stats_up["bytes_sent"]

            # 6. Aggregate
            self.callbacks.on_aggregate_begin(round_num)
            new_params = self.server.aggregate(client_results)

            # 7. Optional: privacy processing after aggregation
            if self.privacy is not None:
                new_params = self.privacy.on_after_aggregate(new_params)

            self.callbacks.on_aggregate_end(round_num)

            # 8. Update server parameters
            self.server.set_parameters(new_params)

            t_round_end = time.perf_counter()

            # 9. Collect round metrics
            round_metrics: dict[str, Any] = {"round": round_num}
            avg_loss = 0.0
            total_samples = 0
            for r in client_results:
                if "loss" in r.metrics:
                    avg_loss += r.metrics["loss"] * r.num_samples
                total_samples += r.num_samples
            if total_samples > 0:
                round_metrics["loss"] = avg_loss / total_samples
            round_metrics["num_clients"] = len(client_results)
            round_metrics["total_samples"] = total_samples

            # Communication statistics
            round_metrics["comm_bytes_down"] = comm_bytes_down
            round_metrics["comm_bytes_up"] = comm_bytes_up
            round_metrics["comm_bytes_total"] = comm_bytes_down + comm_bytes_up
            round_metrics["comm_time_down_s"] = t_down_end - t_down_start
            round_metrics["comm_time_up_s"] = t_up_end - t_up_start
            round_metrics["comm_time_s"] = t_round_end - t_round_start

            history.append(round_metrics)

            # 10. Callbacks
            self.callbacks.on_round_end(round_num, metrics=round_metrics, global_params=self.server.get_parameters())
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
