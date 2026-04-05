"""Abstract inference interface and data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SamplingParams:
    """Parameters controlling text generation."""

    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.0
    stop: list[str] = field(default_factory=list)


@dataclass
class InferenceResult:
    """Container for generation output."""

    prompts: list[str]
    generated_texts: list[str]
    metrics: dict[str, Any] = field(default_factory=dict)


class InferenceEngine(ABC):
    """Abstract base class for LLM inference engines."""

    @abstractmethod
    def load_model(
        self,
        model_name_or_path: str,
        *,
        adapter_path: str | None = None,
        adapter_params: dict[str, Any] | None = None,
        dtype: str = "auto",
        gpu_memory_utilization: float = 0.85,
        **kwargs: Any,
    ) -> None:
        """Load a base model and optionally a LoRA adapter.

        Parameters
        ----------
        model_name_or_path : str
            HuggingFace model name or local path.
        adapter_path : str, optional
            Path to a PEFT/LoRA adapter directory on disk.
        adapter_params : dict, optional
            In-memory LoRA state-dict (e.g. from federated aggregation).
            Will be saved to a temporary directory for loading.
        dtype : str
            Data type (``"auto"``, ``"float16"``, ``"bfloat16"``).
        gpu_memory_utilization : float
            Fraction of GPU memory to reserve (vLLM only).
        """

    @abstractmethod
    def generate(
        self,
        prompts: list[str],
        sampling_params: SamplingParams | None = None,
    ) -> InferenceResult:
        """Generate text completions for the given prompts."""

    @abstractmethod
    def compute_perplexity(
        self,
        texts: list[str],
        batch_size: int = 4,
    ) -> float:
        """Compute perplexity over the given texts."""

    @abstractmethod
    def update_adapter(self, adapter_params: dict[str, Any]) -> None:
        """Hot-swap LoRA adapter weights without reloading the base model."""

    @abstractmethod
    def shutdown(self) -> None:
        """Release resources and clean up temporary files."""
