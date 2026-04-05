from __future__ import annotations

import random
from typing import Any

import torch

from vp.core.config import RoundConfig, TrainResult
from vp.core.graph import FederatedGraph
from vp.strategy.base import Strategy, register_strategy


@register_strategy("fedavg")
class FedAvg(Strategy):
    """Federated Averaging (McMahan et al., 2017).

    Aggregates client parameters by weighted average proportional to
    each client's number of training samples.
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_clients: int = 2,
    ) -> None:
        if not 0.0 < fraction_fit <= 1.0:
            raise ValueError("fraction_fit must be in (0, 1]")
        self.fraction_fit = fraction_fit
        self.min_clients = min_clients

    def configure_round(
        self, round_num: int, graph: FederatedGraph
    ) -> RoundConfig:
        clients = graph.get_clients()
        client_ids = [c.node_id for c in clients]

        num_selected = max(
            self.min_clients,
            int(len(client_ids) * self.fraction_fit),
        )
        num_selected = min(num_selected, len(client_ids))

        if num_selected < len(client_ids):
            selected = random.sample(client_ids, num_selected)
        else:
            selected = client_ids

        return RoundConfig(round_num=round_num, selected_clients=selected)

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        total_samples = sum(r.num_samples for r in client_results)
        if total_samples == 0:
            total_samples = len(client_results)

        aggregated: dict[str, Any] = {}
        first_params = client_results[0].parameters

        for key in first_params:
            weighted_sum = torch.zeros_like(first_params[key], dtype=torch.float)
            for result in client_results:
                weight = result.num_samples / total_samples if total_samples > 0 else 1.0 / len(client_results)
                weighted_sum += result.parameters[key].float() * weight
            aggregated[key] = weighted_sum

        return aggregated
