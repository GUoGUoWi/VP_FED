"""FedUFA — Towards Fair Federated Learning via Unbiased Feature Aggregation.

Reference: He et al., "Towards Fair Federated Learning via Unbiased Feature
Aggregation", IEEE TDSC, Vol. 22 No. 4, Jul/Aug 2025.

Core ideas:
1. Knowledge distillation-based FL: clients train local (potentially
   heterogeneous) models and submit learned *features* (representations)
   on a shared public dataset to the server — no model parameters exchanged.
2. Server trains an *unbiased feature mapper* via adversarial training:
   - A **predictor** maximises task accuracy from the mapped features.
   - A **discriminator** tries to identify fairness-sensitive attributes
     from the mapped features; the mapper is trained to fool it.
3. The mapper removes fairness-sensitive latent features, producing fair
   representations that are sent back to clients for the next round.
4. Hyperparameter α balances accuracy vs. fairness.

This module provides:
- ``FedUFAStrategy``: orchestrates feature collection and mapper training.
- ``FedUFATrainer``: client-side trainer that produces features on public data.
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

class UnbiasedFeatureMapper(nn.Module):
    """Server-side mapper that removes fairness-sensitive features.

    Architecture: Linear → ReLU → Linear (same dimensionality in/out).
    """

    def __init__(self, feature_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        h = hidden_dim or feature_dim
        self.net = nn.Sequential(
            nn.Linear(feature_dim, h),
            nn.ReLU(),
            nn.Linear(h, feature_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Discriminator(nn.Module):
    """Tries to predict the sensitive attribute from mapped features."""

    def __init__(self, feature_dim: int, num_sensitive: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, num_sensitive),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@register_strategy("fedufa")
class FedUFA(Strategy):
    """Fair FL via Unbiased Feature Aggregation.

    Parameters
    ----------
    feature_dim : int
        Dimensionality of client feature vectors.
    num_classes : int
        Number of task classes (for the server predictor).
    num_sensitive : int
        Number of sensitive attribute classes.
    alpha : float
        Trade-off between accuracy (0) and fairness (1).
    mapper_lr : float
        Learning rate for the server-side mapper + predictor + discriminator.
    mapper_epochs : int
        Server-side adversarial training epochs per round.
    fraction_fit : float
        Fraction of clients per round.
    """

    def __init__(
        self,
        feature_dim: int = 128,
        num_classes: int = 2,
        num_sensitive: int = 2,
        alpha: float = 0.4,
        mapper_lr: float = 1e-3,
        mapper_epochs: int = 5,
        fraction_fit: float = 1.0,
    ) -> None:
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.num_sensitive = num_sensitive
        self.alpha = alpha
        self.mapper_lr = mapper_lr
        self.mapper_epochs = mapper_epochs
        self.fraction_fit = fraction_fit

        self.mapper = UnbiasedFeatureMapper(feature_dim)
        self.predictor = nn.Linear(feature_dim, num_classes)
        self.discriminator = Discriminator(feature_dim, num_sensitive)

    def configure_round(
        self, round_num: int, graph: FederatedGraph
    ) -> RoundConfig:
        import random
        clients = graph.get_clients()
        ids = [c.node_id for c in clients]
        n = max(1, int(len(ids) * self.fraction_fit))
        n = min(n, len(ids))
        selected = random.sample(ids, n) if n < len(ids) else ids
        return RoundConfig(round_num=round_num, selected_clients=selected)

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        """Aggregate client features and train the unbiased mapper.

        Each client result is expected to contain:
        - ``parameters["features"]``: Tensor of shape (N, feature_dim)
        - ``parameters["labels"]``: Tensor of shape (N,) — task labels
        - ``parameters["sensitive"]``: Tensor of shape (N,) — sensitive attrs
        """
        if not client_results:
            return global_params

        # Concatenate all client features
        all_features = torch.cat([r.parameters["features"].float() for r in client_results])
        all_labels = torch.cat([r.parameters["labels"].long() for r in client_results])
        all_sensitive = torch.cat([r.parameters["sensitive"].long() for r in client_results])

        # Adversarial training of mapper
        mapper_opt = torch.optim.Adam(
            list(self.mapper.parameters()) + list(self.predictor.parameters()),
            lr=self.mapper_lr,
        )
        disc_opt = torch.optim.Adam(self.discriminator.parameters(), lr=self.mapper_lr)

        for _ in range(self.mapper_epochs):
            # --- Train discriminator ---
            mapped = self.mapper(all_features).detach()
            disc_out = self.discriminator(mapped)
            disc_loss = F.cross_entropy(disc_out, all_sensitive)
            disc_opt.zero_grad()
            disc_loss.backward()
            disc_opt.step()

            # --- Train mapper + predictor (adversarial) ---
            mapped = self.mapper(all_features)
            pred_out = self.predictor(mapped)
            pred_loss = F.cross_entropy(pred_out, all_labels)

            disc_out = self.discriminator(mapped)
            # Mapper tries to *maximise* discriminator loss (fool it)
            fair_loss = -F.cross_entropy(disc_out, all_sensitive)

            total_loss = (1 - self.alpha) * pred_loss + self.alpha * fair_loss
            mapper_opt.zero_grad()
            total_loss.backward()
            mapper_opt.step()

        # Return mapped features as the new "global params"
        with torch.no_grad():
            fair_features = self.mapper(all_features)

        return {
            "fair_features": fair_features,
            **global_params,
        }


class FedUFATrainer(Trainer):
    """Client-side trainer for FedUFA.

    Trains a local model and extracts features on a public dataset.

    Parameters
    ----------
    model : nn.Module
        Local model. Must have a ``forward_features(x)`` method or the
        second-to-last layer output is used.
    public_loader : DataLoader
        Public dataset loader (with labels and sensitive attributes).
    private_loader : DataLoader | None
        Private training data loader.
    lr : float
        Learning rate.
    local_epochs : int
        Local training epochs.
    device : str
        Torch device.
    """

    def __init__(
        self,
        model: nn.Module,
        public_loader: DataLoader,
        private_loader: DataLoader | None = None,
        lr: float = 1e-3,
        local_epochs: int = 1,
        device: str = "cpu",
    ) -> None:
        self.model = copy.deepcopy(model)
        self.public_loader = public_loader
        self.private_loader = private_loader
        self.lr = lr
        self.local_epochs = local_epochs
        self.device = torch.device(device)
        self.criterion = nn.CrossEntropyLoss()
        self.model.to(self.device)

    def setup(self, model: Any, data_loader: Any, **kwargs: Any) -> None:
        self.model = copy.deepcopy(model).to(self.device)
        self.public_loader = data_loader

    def get_parameters(self, trainable_only: bool = True) -> dict[str, Any]:
        return {
            n: p.detach().clone()
            for n, p in self.model.named_parameters()
            if not trainable_only or p.requires_grad
        }

    def set_parameters(self, params: dict[str, Any]) -> None:
        sd = self.model.state_dict()
        sd.update({k: v for k, v in params.items() if k in sd})
        self.model.load_state_dict(sd)

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features using forward_features() or penultimate layer."""
        if hasattr(self.model, "forward_features"):
            return self.model.forward_features(x)
        # Fallback: hook the penultimate layer
        features = []
        def hook_fn(module, input, output):
            features.append(input[0] if isinstance(input, tuple) else input)
        # Find last Linear layer
        last_linear = None
        for m in self.model.modules():
            if isinstance(m, nn.Linear):
                last_linear = m
        if last_linear is None:
            return self.model(x)
        handle = last_linear.register_forward_hook(hook_fn)
        self.model(x)
        handle.remove()
        return features[0] if features else self.model(x)

    def train(self, global_params: dict[str, Any], round_num: int) -> TrainResult:
        # Optional: use fair_features from server to guide local training
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        total_loss = 0.0
        total_samples = 0

        loader = self.private_loader or self.public_loader
        for _ in range(self.local_epochs):
            for batch in loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)
                optimizer.zero_grad()
                out = self.model(x)
                loss = self.criterion(out, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * x.size(0)
                total_samples += x.size(0)

        # Extract features on public dataset
        self.model.eval()
        all_features, all_labels, all_sensitive = [], [], []
        with torch.no_grad():
            for batch in self.public_loader:
                x = batch[0].to(self.device)
                feat = self._extract_features(x)
                all_features.append(feat.cpu())
                if len(batch) > 1:
                    all_labels.append(batch[1])
                if len(batch) > 2:
                    all_sensitive.append(batch[2])

        result_params: dict[str, Any] = {
            "features": torch.cat(all_features),
        }
        if all_labels:
            result_params["labels"] = torch.cat(all_labels)
        if all_sensitive:
            result_params["sensitive"] = torch.cat(all_sensitive)

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        return TrainResult(
            node_id="",
            parameters=result_params,
            num_samples=total_samples,
            metrics={"loss": avg_loss},
        )

    @torch.no_grad()
    def evaluate(self, params: dict[str, Any]) -> EvalResult:
        self.model.eval()
        loader = self.private_loader or self.public_loader
        if loader is None:
            return EvalResult(node_id="", loss=0.0, num_samples=0)
        total_loss = 0.0
        correct = 0
        total = 0
        for batch in loader:
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            out = self.model(x)
            total_loss += self.criterion(out, y).item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
        return EvalResult(
            node_id="",
            loss=total_loss / total if total else 0.0,
            metrics={"accuracy": correct / total if total else 0.0},
            num_samples=total,
        )
