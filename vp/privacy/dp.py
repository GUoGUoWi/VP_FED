from __future__ import annotations

from typing import Any

import torch

from vp.privacy.base import PrivacyModule


class DifferentialPrivacy(PrivacyModule):
    """Client-level differential privacy via per-layer gradient clipping and
    Gaussian noise injection.

    Before a client uploads its parameters, each tensor is clipped to
    ``max_grad_norm`` and then perturbed with Gaussian noise of standard
    deviation ``noise_multiplier * max_grad_norm``.  The server-side
    ``on_after_aggregate`` is a pass-through because noise is applied only
    on the client side.

    Parameters
    ----------
    noise_multiplier:
        Controls the amount of noise relative to the clipping norm.
        Higher values provide stronger privacy at the cost of utility.
    max_grad_norm:
        Maximum L2 norm per parameter tensor.  Tensors whose norm exceeds
        this value are rescaled (per-layer clipping).
    device:
        Torch device on which noise tensors are generated.
    """

    def __init__(
        self,
        noise_multiplier: float,
        max_grad_norm: float,
        device: str = "cpu",
    ) -> None:
        if noise_multiplier < 0.0:
            raise ValueError("noise_multiplier must be non-negative")
        if max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")

        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.device = device

    # ------------------------------------------------------------------
    # PrivacyModule interface
    # ------------------------------------------------------------------

    def on_before_upload(self, params: dict[str, Any]) -> dict[str, Any]:
        """Clip each parameter tensor and add calibrated Gaussian noise."""
        noised: dict[str, Any] = {}
        for key, tensor in params.items():
            clipped = self._clip(tensor)
            noise = torch.normal(
                mean=0.0,
                std=self.noise_multiplier * self.max_grad_norm,
                size=clipped.shape,
                device=self.device,
                dtype=clipped.dtype,
            )
            noised[key] = clipped + noise.to(clipped.device)
        return noised

    def on_after_aggregate(self, params: dict[str, Any]) -> dict[str, Any]:
        """Pass-through -- noise is applied only on the client side."""
        return params

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _clip(self, tensor: torch.Tensor) -> torch.Tensor:
        """Per-layer L2 clipping: rescale *tensor* if its norm exceeds
        ``max_grad_norm``."""
        norm = torch.norm(tensor.float())
        clip_factor = self.max_grad_norm / (norm + 1e-8)
        if clip_factor < 1.0:
            return tensor * clip_factor
        return tensor
