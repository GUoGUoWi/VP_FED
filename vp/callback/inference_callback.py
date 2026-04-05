"""Callback for running inference during federated training."""

from __future__ import annotations

import logging
from typing import Any, Callable

from vp.callback.base import Callback
from vp.inference.base import InferenceEngine, SamplingParams

logger = logging.getLogger("vp.callback.inference")


class InferenceCallback(Callback):
    """Run text generation and/or perplexity evaluation every N rounds.

    Parameters
    ----------
    engine : InferenceEngine
        A loaded inference engine (VLLMEngine or HFEngine).
    prompts : list[str], optional
        Prompts for text generation. If provided, ``engine.generate()`` is
        called every ``every_n_rounds`` rounds.
    eval_texts : list[str], optional
        Texts for perplexity computation. If provided,
        ``engine.compute_perplexity()`` is called every ``every_n_rounds``
        rounds.
    sampling_params : SamplingParams, optional
        Sampling parameters for generation.
    every_n_rounds : int
        Run inference every N rounds (default: 1 = every round).
    on_results : callable, optional
        ``fn(round_num, result)`` called after each inference pass.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        prompts: list[str] | None = None,
        eval_texts: list[str] | None = None,
        sampling_params: SamplingParams | None = None,
        every_n_rounds: int = 1,
        on_results: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> None:
        self.engine = engine
        self.prompts = prompts
        self.eval_texts = eval_texts
        self.sampling_params = sampling_params
        self.every_n_rounds = max(1, every_n_rounds)
        self.on_results = on_results

    def on_round_end(
        self,
        round_num: int,
        metrics: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if (round_num + 1) % self.every_n_rounds != 0:
            return

        # Hot-swap adapter if global_params are provided by the runner
        global_params = kwargs.get("global_params")
        if global_params is not None:
            try:
                self.engine.update_adapter(global_params)
            except Exception as exc:
                logger.warning("Adapter update failed at round %d: %s", round_num, exc)

        result: dict[str, Any] = {}

        # Text generation
        if self.prompts:
            try:
                gen_result = self.engine.generate(self.prompts, self.sampling_params)
                result["generated_texts"] = gen_result.generated_texts
                if metrics is not None:
                    metrics["inference_num_prompts"] = len(self.prompts)
                logger.info("Round %d: generated %d texts", round_num, len(gen_result.generated_texts))
            except Exception as exc:
                logger.warning("Generation failed at round %d: %s", round_num, exc)

        # Perplexity evaluation
        if self.eval_texts:
            try:
                ppl = self.engine.compute_perplexity(self.eval_texts)
                result["perplexity"] = ppl
                if metrics is not None:
                    metrics["perplexity"] = ppl
                logger.info("Round %d: perplexity = %.4f", round_num, ppl)
            except Exception as exc:
                logger.warning("Perplexity computation failed at round %d: %s", round_num, exc)

        if self.on_results is not None and result:
            self.on_results(round_num, result)
