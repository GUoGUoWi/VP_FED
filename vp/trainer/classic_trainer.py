from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from vp.core.config import EvalResult, TrainResult
from vp.trainer.base import Trainer

if TYPE_CHECKING:
    from vp.strategy.base import Strategy


class ClassicTrainer(Trainer):
    """Standard PyTorch training loop for classic federated learning."""

    def __init__(
        self,
        model: nn.Module,
        optimizer_cls: type = torch.optim.SGD,
        criterion: nn.Module | None = None,
        lr: float = 0.01,
        local_epochs: int = 5,
        data_loader: DataLoader | None = None,
        eval_loader: DataLoader | None = None,
        device: str | torch.device = "cpu",
        optimizer_kwargs: dict[str, Any] | None = None,
        strategy: Strategy | None = None,
    ) -> None:
        self.model = copy.deepcopy(model)
        self.optimizer_cls = optimizer_cls
        self.criterion = criterion if criterion is not None else nn.CrossEntropyLoss()
        self.lr = lr
        self.local_epochs = local_epochs
        self.data_loader = data_loader
        self.eval_loader = eval_loader
        self.device = torch.device(device)
        self.optimizer_kwargs = optimizer_kwargs or {}
        self.strategy = strategy
        self.model.to(self.device)

    def setup(self, model: Any, data_loader: Any, **kwargs: Any) -> None:
        self.model = copy.deepcopy(model).to(self.device)
        self.data_loader = data_loader
        if "eval_loader" in kwargs:
            self.eval_loader = kwargs["eval_loader"]

    def get_parameters(self, trainable_only: bool = True) -> dict[str, Any]:
        if trainable_only:
            return {
                name: param.detach().clone()
                for name, param in self.model.named_parameters()
                if param.requires_grad
            }
        return {
            name: param.detach().clone()
            for name, param in self.model.state_dict().items()
        }

    def set_parameters(self, params: dict[str, Any]) -> None:
        state_dict = self.model.state_dict()
        state_dict.update(params)
        self.model.load_state_dict(state_dict)

    def train(self, global_params: dict[str, Any], round_num: int) -> TrainResult:
        # Load global parameters
        self.set_parameters(global_params)
        self.model.train()

        optimizer = self.optimizer_cls(
            self.model.parameters(), lr=self.lr, **self.optimizer_kwargs
        )

        total_loss = 0.0
        total_samples = 0

        for _epoch in range(self.local_epochs):
            for batch in self.data_loader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                optimizer.zero_grad()
                output = self.model(x)
                loss = self.criterion(output, y)

                # Strategy hook: add local regularizer (e.g. FedProx proximal term)
                if self.strategy is not None:
                    reg = self.strategy.local_regularizer(self.model, global_params)
                    if reg is not None:
                        loss = loss + reg

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                total_samples += x.size(0)

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0

        return TrainResult(
            node_id="",  # Will be set by the node
            parameters=self.get_parameters(trainable_only=False),
            num_samples=total_samples // self.local_epochs if self.local_epochs > 0 else total_samples,
            metrics={"loss": avg_loss},
        )

    @torch.no_grad()
    def evaluate(self, params: dict[str, Any]) -> EvalResult:
        self.set_parameters(params)
        self.model.eval()

        loader = self.eval_loader if self.eval_loader is not None else self.data_loader
        if loader is None:
            return EvalResult(node_id="", loss=0.0, num_samples=0)

        total_loss = 0.0
        correct = 0
        total_samples = 0

        for batch in loader:
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            output = self.model(x)
            loss = self.criterion(output, y)
            total_loss += loss.item() * x.size(0)

            preds = output.argmax(dim=1)
            correct += (preds == y).sum().item()
            total_samples += x.size(0)

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        accuracy = correct / total_samples if total_samples > 0 else 0.0

        return EvalResult(
            node_id="",
            loss=avg_loss,
            metrics={"accuracy": accuracy},
            num_samples=total_samples,
        )
