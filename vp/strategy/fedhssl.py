"""FedHSSL — Federated Hybrid Self-Supervised Learning for Vertical FL.

Reference: He et al., "A Hybrid Self-Supervised Learning Framework for
Vertical Federated Learning", 2023.

Core ideas (VFL setting — parties own different *features* of the same samples):
1. Cross-party SSL: aligned samples are used across parties; each party's
   encoder produces representations that are combined and trained with a
   contrastive / self-supervised objective (SimSiam, BYOL, MoCo, etc.).
2. Local SSL: each party independently trains on its own unaligned samples
   using standard SSL augmentations.
3. Partial Model Aggregation (PMA): invariant feature layers shared across
   parties are periodically averaged to boost generalisation.
4. Fine-tuning: after pretraining, a small set of labeled aligned samples
   is used to fine-tune the joint model.

This module provides:
- ``FedHSSLStrategy``: orchestrates the VFL SSL rounds.
- ``FedHSSLTrainer``: per-party trainer that runs local + cross-party SSL.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from vp.core.config import EvalResult, RoundConfig, TrainResult
from vp.core.graph import FederatedGraph
from vp.strategy.base import Strategy, register_strategy
from vp.trainer.base import Trainer

def _simsiam_loss(p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """SimSiam objective: 1 - cosine_similarity, range [0, 2]."""
    z = z.detach()
    p = F.normalize(p, dim=-1)
    z = F.normalize(z, dim=-1)
    return 1.0 - (p * z).sum(dim=-1).mean()


@register_strategy("fedhssl")
class FedHSSL(Strategy):
    """Federated Hybrid Self-Supervised Learning for VFL.

    Parameters
    ----------
    pma_interval : int
        Rounds between partial model aggregation steps.
    pma_layers : list[str] | None
        Parameter name prefixes to aggregate across parties.
        If ``None``, all parameters are aggregated.
    fraction_fit : float
        Fraction of parties selected per round.
    """

    def __init__(
        self,
        pma_interval: int = 5,
        pma_layers: list[str] | None = None,
        fraction_fit: float = 1.0,
    ) -> None:
        self.pma_interval = pma_interval
        self.pma_layers = pma_layers
        self.fraction_fit = fraction_fit

    def configure_round(
        self, round_num: int, graph: FederatedGraph
    ) -> RoundConfig:
        clients = graph.get_clients()
        ids = [c.node_id for c in clients]
        return RoundConfig(round_num=round_num, selected_clients=ids)

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        """Partial Model Aggregation: average only the PMA-eligible layers."""
        if not client_results:
            return global_params

        # Determine which keys to aggregate
        first = client_results[0].parameters
        if self.pma_layers is not None:
            pma_keys = [
                k for k in first
                if any(k.startswith(prefix) for prefix in self.pma_layers)
            ]
        else:
            pma_keys = list(first.keys())

        aggregated: dict[str, Any] = {}
        n = len(client_results)
        for key in first:
            if key in pma_keys:
                stacked = torch.stack([r.parameters[key].float() for r in client_results])
                aggregated[key] = stacked.mean(dim=0)
            else:
                # Non-PMA keys: keep from first client (each party keeps its own)
                aggregated[key] = first[key]

        return aggregated


class FedHSSLTrainer(Trainer):
    """Per-party trainer for FedHSSL.

    Runs two SSL objectives each round:
    1. Local SSL on unaligned data (augmentation-based).
    2. Cross-party SSL on aligned data (using received cross-party features).

    Parameters
    ----------
    encoder : nn.Module
        Local feature encoder.
    projector : nn.Module
        Projection head (maps encoder output to SSL embedding space).
    predictor : nn.Module | None
        Prediction head for asymmetric SSL (SimSiam/BYOL). If ``None``,
        a simple 2-layer MLP is created automatically.
    local_loader : DataLoader
        Loader for local (unaligned) data.
    aligned_loader : DataLoader | None
        Loader for aligned data shared across parties.
    lr : float
        Learning rate.
    local_epochs : int
        Local training epochs per round.
    device : str
        Torch device.
    """

    def __init__(
        self,
        encoder: nn.Module,
        projector: nn.Module,
        predictor: nn.Module | None = None,
        local_loader: DataLoader | None = None,
        aligned_loader: DataLoader | None = None,
        lr: float = 1e-3,
        local_epochs: int = 1,
        device: str = "cpu",
    ) -> None:
        self.encoder = copy.deepcopy(encoder)
        self.projector = copy.deepcopy(projector)
        self.device = torch.device(device)

        if predictor is not None:
            self.predictor = copy.deepcopy(predictor)
        else:
            # Default 2-layer predictor
            dim = self._infer_dim(projector)
            self.predictor = nn.Sequential(
                nn.Linear(dim, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
            )

        self.local_loader = local_loader
        self.aligned_loader = aligned_loader
        self.lr = lr
        self.local_epochs = local_epochs

        self.encoder.to(self.device)
        self.projector.to(self.device)
        self.predictor.to(self.device)

    @staticmethod
    def _infer_dim(projector: nn.Module) -> int:
        """Try to infer output dimension from the last Linear layer."""
        last_linear = None
        for m in projector.modules():
            if isinstance(m, nn.Linear):
                last_linear = m
        return last_linear.out_features if last_linear else 128

    def setup(self, model: Any, data_loader: Any, **kwargs: Any) -> None:
        self.encoder = copy.deepcopy(model).to(self.device)
        self.local_loader = data_loader

    def get_parameters(self, trainable_only: bool = True) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for name, p in self.encoder.named_parameters():
            if not trainable_only or p.requires_grad:
                params[f"encoder.{name}"] = p.detach().clone()
        for name, p in self.projector.named_parameters():
            if not trainable_only or p.requires_grad:
                params[f"projector.{name}"] = p.detach().clone()
        return params

    def set_parameters(self, params: dict[str, Any]) -> None:
        enc_sd = self.encoder.state_dict()
        proj_sd = self.projector.state_dict()
        for k, v in params.items():
            if k.startswith("encoder."):
                enc_sd[k[len("encoder."):]] = v
            elif k.startswith("projector."):
                proj_sd[k[len("projector."):]] = v
        self.encoder.load_state_dict(enc_sd)
        self.projector.load_state_dict(proj_sd)

    def train(self, global_params: dict[str, Any], round_num: int) -> TrainResult:
        self.set_parameters(global_params)
        self.encoder.train()
        self.projector.train()
        self.predictor.train()

        all_params = (
            list(self.encoder.parameters())
            + list(self.projector.parameters())
            + list(self.predictor.parameters())
        )
        optimizer = torch.optim.Adam(all_params, lr=self.lr)

        total_loss = 0.0
        total_samples = 0

        cross_features = global_params.get("cross_features")

        for _ in range(self.local_epochs):
            # --- Local SSL ---
            if self.local_loader is not None:
                for batch in self.local_loader:
                    x = batch[0].to(self.device)
                    # Create two augmented views (simple: add noise)
                    view1 = x + 0.01 * torch.randn_like(x)
                    view2 = x + 0.01 * torch.randn_like(x)

                    z1 = self.projector(self.encoder(view1))
                    z2 = self.projector(self.encoder(view2))
                    p1 = self.predictor(z1)
                    p2 = self.predictor(z2)

                    loss = (_simsiam_loss(p1, z2) + _simsiam_loss(p2, z1)) / 2

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item() * x.size(0)
                    total_samples += x.size(0)

            # --- Cross-party SSL ---
            if cross_features is not None and self.aligned_loader is not None:
                for batch_idx, batch in enumerate(self.aligned_loader):
                    x = batch[0].to(self.device)
                    z_local = self.projector(self.encoder(x))
                    p_local = self.predictor(z_local)

                    bs = x.size(0)
                    start = batch_idx * bs
                    end = start + bs
                    z_cross = cross_features[start:end].to(self.device)

                    loss = _simsiam_loss(p_local, z_cross)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item() * x.size(0)
                    total_samples += x.size(0)

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        return TrainResult(
            node_id="",
            parameters=self.get_parameters(trainable_only=False),
            num_samples=total_samples,
            metrics={"loss": avg_loss},
        )

    @torch.no_grad()
    def evaluate(self, params: dict[str, Any]) -> EvalResult:
        self.set_parameters(params)
        self.encoder.eval()
        return EvalResult(node_id="", loss=0.0, num_samples=0)
