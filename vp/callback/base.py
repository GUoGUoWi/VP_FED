from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("vp.callback")


class Callback:
    """Base class for federated learning callbacks.

    Subclass and override methods to hook into the training loop.
    """

    def on_train_begin(self, **kwargs: Any) -> None:
        """Called at the very start of training."""

    def on_train_end(self, **kwargs: Any) -> None:
        """Called at the very end of training."""

    def on_round_begin(self, round_num: int, **kwargs: Any) -> None:
        """Called at the start of each round."""

    def on_round_end(self, round_num: int, metrics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        """Called at the end of each round."""

    def on_aggregate_begin(self, round_num: int, **kwargs: Any) -> None:
        """Called before aggregation."""

    def on_aggregate_end(self, round_num: int, **kwargs: Any) -> None:
        """Called after aggregation."""


class CallbackList:
    """Container that dispatches events to multiple callbacks."""

    def __init__(self, callbacks: list[Callback] | None = None) -> None:
        self.callbacks = callbacks or []

    def add(self, callback: Callback) -> None:
        self.callbacks.append(callback)

    def on_train_begin(self, **kwargs: Any) -> None:
        for cb in self.callbacks:
            cb.on_train_begin(**kwargs)

    def on_train_end(self, **kwargs: Any) -> None:
        for cb in self.callbacks:
            cb.on_train_end(**kwargs)

    def on_round_begin(self, round_num: int, **kwargs: Any) -> None:
        for cb in self.callbacks:
            cb.on_round_begin(round_num, **kwargs)

    def on_round_end(self, round_num: int, metrics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        for cb in self.callbacks:
            cb.on_round_end(round_num, metrics=metrics, **kwargs)

    def on_aggregate_begin(self, round_num: int, **kwargs: Any) -> None:
        for cb in self.callbacks:
            cb.on_aggregate_begin(round_num, **kwargs)

    def on_aggregate_end(self, round_num: int, **kwargs: Any) -> None:
        for cb in self.callbacks:
            cb.on_aggregate_end(round_num, **kwargs)


class LoggingCallback(Callback):
    """Built-in callback that logs round metrics."""

    def on_round_end(self, round_num: int, metrics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if metrics:
            metrics_str = ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
            logger.info(f"Round {round_num}: {metrics_str}")
        else:
            logger.info(f"Round {round_num}: completed")


class EarlyStoppingCallback(Callback):
    """Stop training when a monitored metric stops improving."""

    def __init__(self, monitor: str = "loss", patience: int = 10, min_delta: float = 0.0, mode: str = "min") -> None:
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best: float | None = None
        self.counter = 0
        self.should_stop = False

    def on_round_end(self, round_num: int, metrics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if metrics is None or self.monitor not in metrics:
            return

        current = metrics[self.monitor]

        if self.best is None:
            self.best = current
            return

        if self.mode == "min":
            improved = current < self.best - self.min_delta
        else:
            improved = current > self.best + self.min_delta

        if improved:
            self.best = current
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info(
                    f"Early stopping triggered at round {round_num} "
                    f"(no improvement for {self.patience} rounds)"
                )
