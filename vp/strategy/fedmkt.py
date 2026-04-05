"""FedMKT — Federated Mutual Knowledge Transfer for Large and Small LMs.

Reference: Fan et al., "FedMKT: Federated Mutual Knowledge Transfer for Large
and Small Language Models", 2024.

Core ideas:
1. Server owns a large model (LLM); each client owns a smaller model (SLM).
   Models may have *different* architectures and tokenizers.
2. Token alignment via Minimum Edit Distance (MinED) maps SLM token ids to
   LLM token ids so that logit distributions can be compared.
3. Selective mutual KD: client SLMs distill from the server LLM's logits on
   a shared public dataset, and the server LLM distills from the aggregated
   SLM logits — but only on tokens where the teacher is more confident
   (selective transfer).
4. No model parameters are exchanged — only logits on the public dataset.

This module provides:
- ``FedMKTStrategy``: the strategy (round orchestration + logit aggregation).
- ``FedMKTTrainer``: a trainer that performs selective KD on a public dataset.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from vp.core.config import RoundConfig, TrainResult
from vp.core.graph import FederatedGraph
from vp.strategy.base import Strategy, register_strategy
from vp.trainer.base import Trainer
from vp.core.config import EvalResult

def _selective_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    threshold: float = 0.0,
) -> torch.Tensor:
    """Selective token-level KL divergence loss.

    Only distill on positions where the teacher's max probability exceeds
    *threshold* (i.e. the teacher is confident).
    """
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        max_prob, _ = teacher_probs.max(dim=-1)
        mask = (max_prob > threshold).float()  # (batch,) or (batch, seq)

    if mask.sum() == 0:
        return torch.tensor(0.0, device=student_logits.device)

    log_student = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_soft = F.softmax(teacher_logits / temperature, dim=-1)

    # KL per sample
    kl = F.kl_div(log_student, teacher_soft, reduction="none").sum(dim=-1)

    # Apply mask and average
    loss = (kl * mask).sum() / mask.sum() * (temperature ** 2)
    return loss


@register_strategy("fedmkt")
class FedMKT(Strategy):
    """Federated Mutual Knowledge Transfer.

    Parameters
    ----------
    temperature : float
        Softmax temperature for knowledge distillation.
    threshold : float
        Confidence threshold for selective transfer.
    fraction_fit : float
        Fraction of clients selected per round.
    min_clients : int
        Minimum clients per round.
    """

    def __init__(
        self,
        temperature: float = 2.0,
        threshold: float = 0.1,
        fraction_fit: float = 1.0,
        min_clients: int = 1,
    ) -> None:
        self.temperature = temperature
        self.threshold = threshold
        self.fraction_fit = fraction_fit
        self.min_clients = min_clients

    def configure_round(
        self, round_num: int, graph: FederatedGraph
    ) -> RoundConfig:
        import random
        clients = graph.get_clients()
        ids = [c.node_id for c in clients]
        n = max(self.min_clients, int(len(ids) * self.fraction_fit))
        n = min(n, len(ids))
        selected = random.sample(ids, n) if n < len(ids) else ids
        return RoundConfig(round_num=round_num, selected_clients=selected)

    def aggregate(
        self,
        global_params: dict[str, Any],
        client_results: list[TrainResult],
    ) -> dict[str, Any]:
        """Aggregate client logits by weighted average.

        In FedMKT, ``client_results[i].parameters`` is expected to contain
        ``{"logits": Tensor}`` rather than model weights.
        """
        if not client_results:
            return global_params

        total = sum(r.num_samples for r in client_results) or len(client_results)
        agg_logits = None
        for r in client_results:
            w = r.num_samples / total
            logits = r.parameters["logits"].float()
            if agg_logits is None:
                agg_logits = logits * w
            else:
                agg_logits = agg_logits + logits * w

        return {"logits": agg_logits}


class FedMKTTrainer(Trainer):
    """Client-side trainer for FedMKT.

    Performs selective knowledge distillation from server logits to the
    local (small) model on a shared public dataset, and returns the
    local model's logits for the server to distill from.

    Parameters
    ----------
    model : nn.Module
        The client's local model.
    public_loader : DataLoader
        DataLoader over the shared public dataset.
    lr : float
        Learning rate for local KD fine-tuning.
    local_epochs : int
        Number of local KD epochs per round.
    temperature : float
        KD temperature.
    threshold : float
        Selective transfer confidence threshold.
    alpha : float
        Weight of KD loss vs. task loss (0 = task only, 1 = KD only).
    device : str
        Torch device.
    """

    def __init__(
        self,
        model: nn.Module,
        public_loader: DataLoader,
        lr: float = 1e-4,
        local_epochs: int = 1,
        temperature: float = 2.0,
        threshold: float = 0.1,
        alpha: float = 0.5,
        device: str = "cpu",
        private_loader: DataLoader | None = None,
    ) -> None:
        self.model = copy.deepcopy(model)
        self.public_loader = public_loader
        self.private_loader = private_loader
        self.lr = lr
        self.local_epochs = local_epochs
        self.temperature = temperature
        self.threshold = threshold
        self.alpha = alpha
        self.device = torch.device(device)
        self.model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()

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
        sd.update(params)
        self.model.load_state_dict(sd)

    def train(self, global_params: dict[str, Any], round_num: int) -> TrainResult:
        """Run selective KD from server logits, return local logits.

        ``global_params`` is expected to contain ``{"logits": Tensor}``
        from the server (teacher logits on the public dataset).
        """
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        teacher_logits = global_params.get("logits")  # may be None on round 0

        total_loss = 0.0
        total_samples = 0

        for _ in range(self.local_epochs):
            for batch_idx, batch in enumerate(self.public_loader):
                x = batch[0].to(self.device)
                y = batch[1].to(self.device) if len(batch) > 1 else None

                optimizer.zero_grad()
                student_out = self.model(x)

                loss = torch.tensor(0.0, device=self.device)

                # Task loss (if labels available)
                if y is not None:
                    task_loss = self.criterion(student_out, y)
                    loss = loss + (1 - self.alpha) * task_loss

                # KD loss from server logits
                if teacher_logits is not None:
                    bs = x.size(0)
                    start = batch_idx * bs
                    end = start + bs
                    t_logits = teacher_logits[start:end].to(self.device)
                    if t_logits.size(-1) != student_out.size(-1):
                        # Truncate/pad to match vocab sizes
                        min_dim = min(t_logits.size(-1), student_out.size(-1))
                        t_logits = t_logits[..., :min_dim]
                        student_out_kd = student_out[..., :min_dim]
                    else:
                        student_out_kd = student_out
                    kd_loss = _selective_kd_loss(
                        student_out_kd, t_logits,
                        temperature=self.temperature,
                        threshold=self.threshold,
                    )
                    loss = loss + self.alpha * kd_loss

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                total_samples += x.size(0)

        # Collect local logits on public dataset for server distillation
        self.model.eval()
        all_logits = []
        with torch.no_grad():
            for batch in self.public_loader:
                x = batch[0].to(self.device)
                all_logits.append(self.model(x).cpu())
        local_logits = torch.cat(all_logits, dim=0)

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        return TrainResult(
            node_id="",
            parameters={"logits": local_logits},
            num_samples=total_samples,
            metrics={"loss": avg_loss},
        )

    @torch.no_grad()
    def evaluate(self, params: dict[str, Any]) -> EvalResult:
        loader = self.private_loader or self.public_loader
        if loader is None:
            return EvalResult(node_id="", loss=0.0, num_samples=0)
        self.model.eval()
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
