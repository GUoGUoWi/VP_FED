"""vLLM-based inference engine for high-throughput text generation."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch

from vp.inference.base import InferenceEngine, InferenceResult, SamplingParams

logger = logging.getLogger("vp.inference.vllm")


def _require_vllm():
    """Lazy import guard for vLLM."""
    try:
        import vllm  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "vLLM is required for VLLMEngine. Install it with: "
            "pip install 'vp[inference]'  or  pip install vllm"
        ) from exc


def _save_adapter_params(
    params: dict[str, Any],
    model_name: str,
    tmp_dir: str,
) -> str:
    """Save in-memory LoRA state-dict as a PEFT-format adapter directory.

    Creates ``adapter_model.safetensors`` and ``adapter_config.json`` so that
    vLLM's ``LoRARequest`` can load them.

    Returns the path to the adapter directory.
    """
    from safetensors.torch import save_file

    adapter_dir = Path(tmp_dir) / "vp_lora_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    # Save weights
    tensors = {k: v if isinstance(v, torch.Tensor) else torch.tensor(v) for k, v in params.items()}
    save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))

    # Infer rank from first lora_A tensor
    rank = 8
    for key, tensor in tensors.items():
        if "lora_A" in key or "lora_a" in key:
            rank = tensor.shape[0]
            break

    # Write minimal adapter_config.json
    config = {
        "peft_type": "LORA",
        "base_model_name_or_path": model_name,
        "r": rank,
        "lora_alpha": rank,
        "target_modules": _infer_target_modules(tensors),
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(config, indent=2))

    return str(adapter_dir)


def _infer_target_modules(tensors: dict[str, torch.Tensor]) -> list[str]:
    """Extract target module names from LoRA parameter keys."""
    modules = set()
    for key in tensors:
        # Typical key: base_model.model.layers.0.self_attn.q_proj.lora_A.weight
        parts = key.replace(".lora_A.weight", "").replace(".lora_B.weight", "")
        parts = parts.replace(".lora_A.default.weight", "").replace(".lora_B.default.weight", "")
        # Get the last component (e.g. "q_proj")
        module_name = parts.split(".")[-1]
        if module_name not in ("weight", "bias"):
            modules.add(module_name)
    return sorted(modules) or ["q_proj", "v_proj"]


class VLLMEngine(InferenceEngine):
    """Inference engine backed by vLLM for high-throughput generation."""

    def __init__(self) -> None:
        self._llm = None
        self._model_name: str = ""
        self._adapter_path: str | None = None
        self._tmp_dir: str | None = None
        self._adapter_id: int = 0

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
        _require_vllm()
        from vllm import LLM

        self._model_name = model_name_or_path
        self._tmp_dir = tempfile.mkdtemp(prefix="vp_vllm_")

        # Resolve adapter
        if adapter_params is not None:
            self._adapter_path = _save_adapter_params(
                adapter_params, model_name_or_path, self._tmp_dir,
            )
        elif adapter_path is not None:
            self._adapter_path = adapter_path

        enable_lora = self._adapter_path is not None

        self._llm = LLM(
            model=model_name_or_path,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_lora=enable_lora,
            max_lora_rank=kwargs.get("max_lora_rank", 64),
            **{k: v for k, v in kwargs.items() if k != "max_lora_rank"},
        )
        logger.info(
            "vLLM engine loaded: model=%s, lora=%s",
            model_name_or_path,
            self._adapter_path or "none",
        )

    def generate(
        self,
        prompts: list[str],
        sampling_params: SamplingParams | None = None,
    ) -> InferenceResult:
        if self._llm is None:
            raise RuntimeError("Call load_model() before generate()")

        from vllm import SamplingParams as VLLMSamplingParams
        from vllm.lora.request import LoRARequest

        sp = sampling_params or SamplingParams()
        vllm_sp = VLLMSamplingParams(
            max_tokens=sp.max_tokens,
            temperature=sp.temperature,
            top_p=sp.top_p,
            top_k=sp.top_k,
            repetition_penalty=sp.repetition_penalty,
            stop=sp.stop or None,
        )

        lora_request = None
        if self._adapter_path is not None:
            self._adapter_id += 1
            lora_request = LoRARequest(
                lora_name=f"vp_adapter_{self._adapter_id}",
                lora_int_id=self._adapter_id,
                lora_local_path=self._adapter_path,
            )

        outputs = self._llm.generate(prompts, vllm_sp, lora_request=lora_request)
        generated_texts = [out.outputs[0].text for out in outputs]

        return InferenceResult(
            prompts=prompts,
            generated_texts=generated_texts,
            metrics={"num_prompts": len(prompts)},
        )

    def compute_perplexity(
        self,
        texts: list[str],
        batch_size: int = 4,
    ) -> float:
        if self._llm is None:
            raise RuntimeError("Call load_model() before compute_perplexity()")

        from vllm import SamplingParams as VLLMSamplingParams
        from vllm.lora.request import LoRARequest

        vllm_sp = VLLMSamplingParams(
            max_tokens=1,
            temperature=0.0,
            prompt_logprobs=1,
        )

        lora_request = None
        if self._adapter_path is not None:
            self._adapter_id += 1
            lora_request = LoRARequest(
                lora_name=f"vp_adapter_{self._adapter_id}",
                lora_int_id=self._adapter_id,
                lora_local_path=self._adapter_path,
            )

        total_log_prob = 0.0
        total_tokens = 0

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            outputs = self._llm.generate(batch, vllm_sp, lora_request=lora_request)

            for output in outputs:
                if output.prompt_logprobs is not None:
                    for token_logprob in output.prompt_logprobs:
                        if token_logprob is not None:
                            for logprob_val in token_logprob.values():
                                total_log_prob += logprob_val.logprob
                                total_tokens += 1

        if total_tokens == 0:
            return float("inf")

        import math
        avg_neg_log_prob = -total_log_prob / total_tokens
        return math.exp(avg_neg_log_prob)

    def update_adapter(self, adapter_params: dict[str, Any]) -> None:
        if self._llm is None:
            raise RuntimeError("Call load_model() before update_adapter()")
        if self._tmp_dir is None:
            self._tmp_dir = tempfile.mkdtemp(prefix="vp_vllm_")

        self._adapter_path = _save_adapter_params(
            adapter_params, self._model_name, self._tmp_dir,
        )
        logger.info("vLLM adapter updated at %s", self._adapter_path)

    def shutdown(self) -> None:
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None
        self._llm = None
        self._adapter_path = None
        logger.info("vLLM engine shut down")
