from __future__ import annotations

import logging
from typing import Any, Callable

from vp.core.config import EvalResult, TrainResult
from vp.trainer.base import Trainer

logger = logging.getLogger("vp.trainer.llm")


def _require_transformers() -> Any:
    try:
        import transformers
        return transformers
    except ImportError:
        raise ImportError(
            "transformers is required for LLMTrainer. "
            "Install it with: pip install transformers  "
            "or: pip install vp[llm]"
        ) from None


def _require_peft() -> Any:
    try:
        import peft
        return peft
    except ImportError:
        raise ImportError(
            "peft is required for LLMTrainer. "
            "Install it with: pip install peft  "
            "or: pip install vp[llm]"
        ) from None


class LLMTrainer(Trainer):
    """Trainer for large language models using HuggingFace Transformers + PEFT.

    Supports LoRA and other adapter-based methods.  By default, only adapter
    parameters are communicated between nodes, drastically reducing bandwidth.

    Optionally integrates with DeepSpeed for efficient large-model training.

    Parameters
    ----------
    model_name_or_path:
        HuggingFace model identifier or local path.
    peft_config:
        A ``peft.PeftConfig`` (e.g. ``LoraConfig``) describing the adapter.
    deepspeed_config:
        Path to a DeepSpeed JSON config, a dict, or ``None`` to disable.
    data_loader:
        An iterable (typically a ``torch.utils.data.DataLoader``) that yields
        batches.  Each batch should be a dict compatible with the model's
        ``forward()`` (e.g. ``input_ids``, ``attention_mask``, ``labels``).
    local_epochs:
        Number of local training epochs per round.
    lr:
        Learning rate.
    custom_loss_fn:
        Optional callable ``(model_output, batch) -> loss``.  When provided,
        this replaces the model's built-in loss.
    device:
        Torch device string.
    max_length:
        Maximum sequence length (used during tokenisation if needed).
    gradient_accumulation_steps:
        Number of micro-batches to accumulate before an optimizer step.
    model:
        Pre-loaded model instance.  When provided, ``model_name_or_path`` is
        only used to load the tokenizer.  This is useful for sharing a single
        base model across multiple clients in simulation mode to save memory.
    """

    def __init__(
        self,
        model_name_or_path: str,
        peft_config: Any = None,
        deepspeed_config: str | dict[str, Any] | None = None,
        data_loader: Any = None,
        eval_loader: Any = None,
        local_epochs: int = 1,
        lr: float = 5e-5,
        custom_loss_fn: Callable[..., Any] | None = None,
        device: str = "cpu",
        max_length: int = 512,
        gradient_accumulation_steps: int = 1,
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        _require_transformers()
        peft_mod = _require_peft()

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name_or_path = model_name_or_path
        self.peft_config = peft_config
        self.deepspeed_config = deepspeed_config
        self.data_loader = data_loader
        self.eval_loader = eval_loader
        self.local_epochs = local_epochs
        self.lr = lr
        self.custom_loss_fn = custom_loss_fn
        self.device = torch.device(device)
        self.max_length = max_length
        self.gradient_accumulation_steps = gradient_accumulation_steps

        # Load base model (or use pre-loaded model)
        if model is not None:
            logger.info("Using pre-loaded model")
            self.model = model
        else:
            logger.info(f"Loading model: {model_name_or_path}")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                torch_dtype=torch.float32,
            )

        # Apply PEFT adapter
        if peft_config is not None:
            logger.info("Applying PEFT adapter")
            self.model = peft_mod.get_peft_model(self.model, peft_config)
            self.model.print_trainable_parameters()

        # DeepSpeed integration
        self._ds_engine = None
        if deepspeed_config is not None:
            self._init_deepspeed(deepspeed_config)
        else:
            self.model.to(self.device)

        # Load tokenizer (or use pre-loaded tokenizer)
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _init_deepspeed(self, ds_config: str | dict[str, Any]) -> None:
        """Initialize DeepSpeed engine."""
        try:
            import deepspeed
            import torch
        except ImportError:
            raise ImportError(
                "deepspeed is required when deepspeed_config is provided. "
                "Install it with: pip install deepspeed  "
                "or: pip install vp[llm]"
            ) from None

        optimizer = torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=self.lr,
        )
        self._ds_engine, _, _, _ = deepspeed.initialize(
            model=self.model,
            optimizer=optimizer,
            config=ds_config,
        )
        self.model = self._ds_engine.module

    def setup(self, model: Any, data_loader: Any, **kwargs: Any) -> None:
        self.data_loader = data_loader
        if "eval_loader" in kwargs:
            self.eval_loader = kwargs["eval_loader"]

    def get_parameters(self, trainable_only: bool = True) -> dict[str, Any]:
        """Return model parameters.

        When *trainable_only* is True (default), returns **only** adapter /
        LoRA parameters – the key optimisation that reduces communication
        volume for large-model federated learning.
        """
        import torch

        params: dict[str, Any] = {}
        for name, param in self.model.named_parameters():
            if trainable_only and not param.requires_grad:
                continue
            params[name] = param.detach().clone().cpu()
        return params

    def set_parameters(self, params: dict[str, Any]) -> None:
        """Load adapter parameters into the model.

        Only keys present in *params* are updated; frozen base-model
        parameters remain untouched.
        """
        current_state = self.model.state_dict()
        for name, value in params.items():
            if name in current_state:
                current_state[name] = value.to(current_state[name].device)
        self.model.load_state_dict(current_state)

    def train(self, global_params: dict[str, Any], round_num: int) -> TrainResult:
        """Run local training and return adapter parameters."""
        import torch

        # Load global adapter parameters
        self.set_parameters(global_params)
        self.model.train()

        if self._ds_engine is not None:
            return self._train_deepspeed(round_num)

        optimizer = torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=self.lr,
        )

        total_loss = 0.0
        total_samples = 0
        step = 0

        for _epoch in range(self.local_epochs):
            for batch_idx, batch in enumerate(self.data_loader):
                # Move batch to device
                if isinstance(batch, dict):
                    batch = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in batch.items()}

                if self.custom_loss_fn is not None:
                    outputs = self.model(**batch)
                    loss = self.custom_loss_fn(outputs, batch)
                else:
                    outputs = self.model(**batch)
                    loss = outputs.loss

                loss = loss / self.gradient_accumulation_steps
                loss.backward()

                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    step += 1

                total_loss += loss.item() * self.gradient_accumulation_steps
                batch_size = batch.get("input_ids", next(iter(batch.values()))).size(0) if isinstance(batch, dict) else 1
                total_samples += batch_size

        avg_loss = total_loss / max(step, 1)

        return TrainResult(
            node_id="",
            parameters=self.get_parameters(trainable_only=True),
            num_samples=total_samples // max(self.local_epochs, 1),
            metrics={"loss": avg_loss},
        )

    def _train_deepspeed(self, round_num: int) -> TrainResult:
        """Training loop using DeepSpeed engine."""
        total_loss = 0.0
        total_samples = 0
        step = 0

        for _epoch in range(self.local_epochs):
            for batch in self.data_loader:
                if isinstance(batch, dict):
                    batch = {
                        k: v.to(self._ds_engine.device) if hasattr(v, "to") else v
                        for k, v in batch.items()
                    }

                if self.custom_loss_fn is not None:
                    outputs = self._ds_engine(**batch)
                    loss = self.custom_loss_fn(outputs, batch)
                else:
                    outputs = self._ds_engine(**batch)
                    loss = outputs.loss

                self._ds_engine.backward(loss)
                self._ds_engine.step()
                step += 1

                total_loss += loss.item()
                batch_size = batch.get("input_ids", next(iter(batch.values()))).size(0) if isinstance(batch, dict) else 1
                total_samples += batch_size

        avg_loss = total_loss / max(step, 1)

        return TrainResult(
            node_id="",
            parameters=self.get_parameters(trainable_only=True),
            num_samples=total_samples // max(self.local_epochs, 1),
            metrics={"loss": avg_loss},
        )

    def evaluate(self, params: dict[str, Any]) -> EvalResult:
        """Evaluate the model (typically on a held-out set)."""
        import torch

        self.set_parameters(params)
        self.model.eval()

        loader = self.eval_loader if self.eval_loader is not None else self.data_loader
        if loader is None:
            return EvalResult(node_id="", loss=0.0, num_samples=0)

        total_loss = 0.0
        total_samples = 0

        with torch.no_grad():
            for batch in loader:
                if isinstance(batch, dict):
                    batch = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in batch.items()}

                if self.custom_loss_fn is not None:
                    outputs = self.model(**batch)
                    loss = self.custom_loss_fn(outputs, batch)
                else:
                    outputs = self.model(**batch)
                    loss = outputs.loss

                batch_size = batch.get("input_ids", next(iter(batch.values()))).size(0) if isinstance(batch, dict) else 1
                total_loss += loss.item() * batch_size
                total_samples += batch_size

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0

        return EvalResult(
            node_id="",
            loss=avg_loss,
            num_samples=total_samples,
        )
