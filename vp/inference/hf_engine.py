"""HuggingFace Transformers fallback inference engine."""

from __future__ import annotations

import logging
import math
from typing import Any

import torch

from vp.inference.base import InferenceEngine, InferenceResult, SamplingParams

logger = logging.getLogger("vp.inference.hf")


def _require_transformers():
    """Lazy import guard for transformers."""
    try:
        import transformers  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "transformers is required for HFEngine. Install it with: "
            "pip install transformers"
        ) from exc


class HFEngine(InferenceEngine):
    """Inference engine using HuggingFace Transformers (CPU/GPU fallback)."""

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._device: torch.device = torch.device("cpu")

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
        _require_transformers()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Resolve dtype
        torch_dtype = None
        if dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif dtype == "auto":
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=kwargs.get("trust_remote_code", True),
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            trust_remote_code=kwargs.get("trust_remote_code", True),
            device_map="auto" if torch.cuda.is_available() else None,
        )

        # Load adapter from disk
        if adapter_path is not None:
            try:
                from peft import PeftModel
                self._model = PeftModel.from_pretrained(self._model, adapter_path)
                logger.info("Loaded PEFT adapter from %s", adapter_path)
            except ImportError:
                logger.warning("peft not installed; skipping adapter loading from path")

        # Load adapter from in-memory params
        if adapter_params is not None:
            self.update_adapter(adapter_params)

        if not torch.cuda.is_available():
            self._model = self._model.to(self._device)

        self._model.eval()
        logger.info("HF engine loaded: model=%s, device=%s", model_name_or_path, self._device)

    def generate(
        self,
        prompts: list[str],
        sampling_params: SamplingParams | None = None,
    ) -> InferenceResult:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Call load_model() before generate()")

        sp = sampling_params or SamplingParams()

        generated_texts: list[str] = []
        for prompt in prompts:
            inputs = self._tokenizer(prompt, return_tensors="pt", padding=True)
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=sp.max_tokens,
                    temperature=max(sp.temperature, 1e-7),
                    top_p=sp.top_p,
                    top_k=sp.top_k,
                    repetition_penalty=sp.repetition_penalty,
                    do_sample=sp.temperature > 0,
                    pad_token_id=self._tokenizer.pad_token_id,
                )

            # Decode only the newly generated tokens
            input_len = inputs["input_ids"].shape[1]
            new_tokens = output_ids[0][input_len:]
            text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
            generated_texts.append(text)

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
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Call load_model() before compute_perplexity()")

        total_log_prob = 0.0
        total_tokens = 0

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encodings = self._tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True,
            )
            input_ids = encodings["input_ids"].to(self._device)
            attention_mask = encodings["attention_mask"].to(self._device)

            with torch.no_grad():
                outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)

            logits = outputs.logits  # (batch, seq_len, vocab)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous()

            log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
            token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

            # Mask out padding tokens
            masked_log_probs = token_log_probs * shift_mask
            total_log_prob += masked_log_probs.sum().item()
            total_tokens += shift_mask.sum().item()

        if total_tokens == 0:
            return float("inf")

        avg_neg_log_prob = -total_log_prob / total_tokens
        return math.exp(avg_neg_log_prob)

    def update_adapter(self, adapter_params: dict[str, Any]) -> None:
        if self._model is None:
            raise RuntimeError("Call load_model() before update_adapter()")

        # Direct in-memory weight update
        state_dict = self._model.state_dict()
        updated = 0
        for key, value in adapter_params.items():
            if key in state_dict:
                if not isinstance(value, torch.Tensor):
                    value = torch.tensor(value)
                state_dict[key] = value.to(state_dict[key].device)
                updated += 1

        if updated > 0:
            self._model.load_state_dict(state_dict, strict=False)
            logger.info("HF adapter updated: %d parameters replaced in-memory", updated)
        else:
            logger.warning("No matching parameters found for adapter update")

    def shutdown(self) -> None:
        del self._model
        del self._tokenizer
        self._model = None
        self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("HF engine shut down")
