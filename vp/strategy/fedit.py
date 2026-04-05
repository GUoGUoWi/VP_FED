"""FedIT — Federated Instruction Tuning of LLMs with LoRA.

Reference: Zhang et al., "Towards Building the Federated GPT:
Federated Instruction Tuning", 2024.

Standard FL + LoRA adapters for instruction tuning.  Only LoRA
adapter parameters are communicated; base model stays frozen.
"""

from __future__ import annotations

from vp.strategy.base import register_strategy
from vp.strategy.fedavg import FedAvg


@register_strategy("fedit")
class FedIT(FedAvg):
    """Federated Instruction Tuning — FedAvg on LoRA adapters.

    The base LLM is frozen; only LoRA adapter weights are aggregated.
    Use with ``vp.trainer.LLMTrainer`` or any trainer that only
    communicates trainable (adapter) parameters.
    """
    pass
