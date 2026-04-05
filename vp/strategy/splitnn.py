"""SplitNN — Split Learning for Vertical Federated Learning.

Reference: Vepakomma et al., "Split learning for health: Distributed deep
learning without sharing raw patient data", NeurIPS Workshop 2018.

The model is split at a cut layer: clients compute up to the cut layer
and send activations to the server, which completes the forward pass.
Gradients at the cut layer are sent back for client-side backprop.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from vp.core.config import EvalResult, RoundConfig, TrainResult
from vp.core.graph import FederatedGraph
from vp.strategy.base import Strategy, register_strategy
from vp.trainer.base import Trainer


@register_strategy("splitnn")
class SplitNN(Strategy):
    """Split Learning strategy for VFL.

    Parameters
    ----------
    server_model : nn.Module
        The server-side portion of the model (from cut layer to output).
    lr : float
        Server-side learning rate.
    """

    def __init__(
        self,
        server_model: nn.Module | None = None,
        lr: float = 1e-3,
    ) -> None:
        self.server_model = server_model
        self.lr = lr
        self._server_opt = None

    def configure_round(
        self, round_num: int, graph: FederatedGraph
    ) -> RoundConfig:
        clients = graph.get_clients()
        return RoundConfig(
            round_num=round_num,
            selected_clients=[c.node_id for c in clients],
        )

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        """In SplitNN, 'aggregation' is the server forward + backward pass.

        Client results contain activations at the cut layer.
        Returns gradients at the cut layer for clients to backprop.
        """
        if not client_results or self.server_model is None:
            return global_params

        if self._server_opt is None:
            self._server_opt = torch.optim.Adam(
                self.server_model.parameters(), lr=self.lr
            )

        # Concatenate client activations and labels
        activations = torch.cat([
            r.parameters["activations"] for r in client_results
        ])
        labels = torch.cat([
            r.parameters["labels"] for r in client_results
        ])

        activations.requires_grad_(True)

        # Server forward
        output = self.server_model(activations)
        loss = nn.functional.cross_entropy(output, labels)

        # Server backward
        self._server_opt.zero_grad()
        loss.backward()
        self._server_opt.step()

        return {
            "cut_gradients": activations.grad.detach(),
            "loss": loss.item(),
        }


class SplitNNTrainer(Trainer):
    """Client-side trainer for SplitNN (computes up to cut layer)."""

    def __init__(
        self,
        client_model: nn.Module,
        data_loader: DataLoader | None = None,
        lr: float = 1e-3,
        device: str = "cpu",
    ) -> None:
        self.model = copy.deepcopy(client_model)
        self.data_loader = data_loader
        self.lr = lr
        self.device = torch.device(device)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def setup(self, model: Any, data_loader: Any, **kwargs: Any) -> None:
        self.model = copy.deepcopy(model).to(self.device)
        self.data_loader = data_loader

    def get_parameters(self, trainable_only: bool = True) -> dict[str, Any]:
        return {n: p.detach().clone() for n, p in self.model.named_parameters()
                if not trainable_only or p.requires_grad}

    def set_parameters(self, params: dict[str, Any]) -> None:
        # Apply cut gradients from server
        cut_grads = params.get("cut_gradients")
        if cut_grads is not None and hasattr(self, "_last_activations"):
            self._last_activations.backward(cut_grads.to(self.device))
            self.optimizer.step()

    def train(self, global_params: dict[str, Any], round_num: int) -> TrainResult:
        self.model.train()
        all_acts, all_labels = [], []
        for batch in self.data_loader:
            x = batch[0].to(self.device)
            y = batch[1] if len(batch) > 1 else torch.zeros(x.size(0), dtype=torch.long)
            self.optimizer.zero_grad()
            act = self.model(x)
            all_acts.append(act.detach().cpu())
            all_labels.append(y)
        self._last_activations = torch.cat(all_acts)
        return TrainResult(
            node_id="",
            parameters={"activations": torch.cat(all_acts), "labels": torch.cat(all_labels)},
            num_samples=sum(b[0].size(0) for b in self.data_loader),
            metrics={},
        )

    @torch.no_grad()
    def evaluate(self, params: dict[str, Any]) -> EvalResult:
        return EvalResult(node_id="", loss=0.0, num_samples=0)
