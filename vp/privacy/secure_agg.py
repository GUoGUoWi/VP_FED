from __future__ import annotations

from typing import Any

import torch

from vp.privacy.base import PrivacyModule


class SecureAggregation(PrivacyModule):
    """Simplified simulation of secure aggregation for pedagogical use.

    In a real secure-aggregation protocol each client splits its parameters
    into secret shares and distributes them so that the server can only
    recover the *aggregate* -- never individual updates.  This class
    simulates the core idea by adding a random mask to each client's
    parameters before upload; in a true multi-party setting the masks of
    all participants cancel out during aggregation.

    .. warning::

       This implementation is **not** cryptographically secure.  It is
       intended as a framework placeholder that preserves the correct API
       surface and can be swapped for a production implementation later.

    Parameters
    ----------
    threshold:
        Minimum number of participants required for the aggregation to
        proceed.  The value is stored for protocol-level checks but is
        not enforced inside the privacy module itself (enforcement is the
        responsibility of the orchestration layer).
    """

    def __init__(self, threshold: int) -> None:
        if threshold < 1:
            raise ValueError("threshold must be at least 1")
        self.threshold = threshold
        self._mask: dict[str, torch.Tensor] | None = None

    # ------------------------------------------------------------------
    # PrivacyModule interface
    # ------------------------------------------------------------------

    def on_before_upload(self, params: dict[str, Any]) -> dict[str, Any]:
        """Add a random mask to each parameter tensor (simulated secret sharing)."""
        mask = self.generate_mask(params)
        self._mask = mask

        masked: dict[str, Any] = {}
        for key, tensor in params.items():
            masked[key] = tensor + mask[key].to(tensor.device)
        return masked

    def on_after_aggregate(self, params: dict[str, Any]) -> dict[str, Any]:
        """Pass-through.

        In a real secure-aggregation protocol the random masks of all
        participants cancel out during summation, so no explicit unmasking
        step is required on the server.
        """
        return params

    # ------------------------------------------------------------------
    # Mask generation
    # ------------------------------------------------------------------

    def generate_mask(self, params: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Create random tensors matching the shapes and dtypes of *params*.

        Each mask element is drawn from a standard normal distribution
        (mean 0, std 1).  In a real protocol, these masks would be
        derived from pairwise shared secrets so that they sum to zero
        across all participants.
        """
        mask: dict[str, torch.Tensor] = {}
        for key, tensor in params.items():
            mask[key] = torch.randn_like(tensor)
        return mask
