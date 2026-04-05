"""FedMA — Federated Learning with Matched Averaging.

Reference: Wang et al., "Federated Learning with Matched Averaging",
ICLR 2020.

Matches neurons across client models using the Hungarian algorithm
before averaging, handling permutation invariance of neural networks.
"""

from __future__ import annotations

from typing import Any

import torch

from vp.core.config import TrainResult
from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


def _match_and_average_linear(
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simple greedy neuron matching for Linear layers.

    Uses cosine similarity to greedily match neurons from each client
    to the first client's ordering, then averages.
    """
    import torch.nn.functional as F

    ref_w = weights[0]  # (out, in)
    n = len(weights)
    matched_w = [ref_w]
    matched_b = [biases[0]]

    for i in range(1, n):
        w = weights[i]
        # Cosine similarity matrix between ref and client neurons
        sim = F.cosine_similarity(
            ref_w.unsqueeze(1), w.unsqueeze(0), dim=2
        )  # (out_ref, out_client)
        # Greedy matching
        perm = []
        used = set()
        for j in range(sim.size(0)):
            row = sim[j].clone()
            for u in used:
                row[u] = -2.0
            best = row.argmax().item()
            perm.append(best)
            used.add(best)
        perm_t = torch.tensor(perm, dtype=torch.long)
        matched_w.append(w[perm_t])
        matched_b.append(biases[i][perm_t])

    avg_w = torch.stack(matched_w).mean(dim=0)
    avg_b = torch.stack(matched_b).mean(dim=0)
    return avg_w, avg_b


@register_strategy("fedma")
class FedMA(FedAvg):
    """Federated Matched Averaging with neuron alignment.

    Applies greedy neuron matching on Linear layer weights before
    averaging.  Non-Linear parameters are averaged directly.
    """

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        if not client_results:
            return global_params

        # Group weight/bias pairs
        keys = list(client_results[0].parameters.keys())
        weight_keys = [k for k in keys if "weight" in k]
        bias_keys = [k for k in keys if "bias" in k]

        aggregated: dict[str, Any] = {}

        for wk in weight_keys:
            bk = wk.replace("weight", "bias")
            if bk in bias_keys and client_results[0].parameters[wk].dim() == 2:
                ws = [r.parameters[wk].float() for r in client_results]
                bs = [r.parameters[bk].float() for r in client_results]
                avg_w, avg_b = _match_and_average_linear(ws, bs)
                aggregated[wk] = avg_w
                aggregated[bk] = avg_b
            else:
                stacked = torch.stack([r.parameters[wk].float() for r in client_results])
                aggregated[wk] = stacked.mean(dim=0)

        # Average remaining keys
        for k in keys:
            if k not in aggregated:
                stacked = torch.stack([r.parameters[k].float() for r in client_results])
                aggregated[k] = stacked.mean(dim=0)

        return aggregated
