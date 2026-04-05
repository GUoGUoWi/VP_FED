from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class PrivacyModule(ABC):
    """Abstract base class for privacy-preserving mechanisms."""

    @abstractmethod
    def on_before_upload(self, params: dict[str, Any]) -> dict[str, Any]:
        """Process parameters before client uploads (e.g., add noise, encrypt)."""

    @abstractmethod
    def on_after_aggregate(self, params: dict[str, Any]) -> dict[str, Any]:
        """Process parameters after server aggregation."""
