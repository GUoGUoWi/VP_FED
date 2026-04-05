from __future__ import annotations

from typing import Any

import torch

from vp.core.config import RoundConfig, TrainResult
from vp.core.graph import FederatedGraph
from vp.strategy.base import Strategy, register_strategy


@register_strategy("gossip")
class GossipAvg(Strategy):
    """Gossip Averaging for decentralised federated learning.

    Each peer mixes its own parameters with the average of its
    neighbours' parameters using a configurable ``mixing_weight``:

        new_params[key] = mixing_weight * own_params[key]
                        + (1 - mixing_weight) * avg_neighbor_params[key]

    A ``mixing_weight`` of 0.5 gives equal weight to the peer's own
    parameters and the average of received neighbour parameters.
    Values closer to 1.0 retain more of the peer's own parameters;
    values closer to 0.0 favour the neighbours.
    """

    def __init__(self, mixing_weight: float = 0.5) -> None:
        if not 0.0 <= mixing_weight <= 1.0:
            raise ValueError("mixing_weight must be in [0, 1]")
        self.mixing_weight = mixing_weight

    # ── Round configuration ───────────────────────────────────────────

    def configure_round(
        self, round_num: int, graph: FederatedGraph
    ) -> RoundConfig:
        """Return all peer IDs as participants (fully decentralised)."""
        peers = graph.get_peers()
        peer_ids = [p.node_id for p in peers]
        return RoundConfig(round_num=round_num, selected_clients=peer_ids)

    # ── Aggregation ───────────────────────────────────────────────────

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        """Weighted mixing of own parameters and average neighbour parameters.

        Parameters
        ----------
        global_params:
            The calling peer's current (own) parameters.
        client_results:
            ``TrainResult`` objects wrapping the parameters received from
            neighbouring peers.  ``num_samples`` is unused; only the
            parameter tensors matter.
        """
        if not client_results:
            return global_params

        # Compute the element-wise average across all neighbour parameters.
        first_params = client_results[0].parameters
        avg_neighbor: dict[str, Any] = {}

        for key in first_params:
            stacked = torch.stack(
                [r.parameters[key].float() for r in client_results]
            )
            avg_neighbor[key] = stacked.mean(dim=0)

        # Mix own parameters with the neighbour average.
        new_params: dict[str, Any] = {}
        alpha = self.mixing_weight

        for key in global_params:
            own_tensor = global_params[key].float()
            neighbor_tensor = avg_neighbor[key]
            new_params[key] = alpha * own_tensor + (1.0 - alpha) * neighbor_tensor

        return new_params
