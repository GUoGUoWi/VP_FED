from __future__ import annotations

import io
from typing import Any

import torch


def serialize_parameters(params: dict[str, Any]) -> bytes:
    """Serialize model parameters (state dict) to bytes."""
    buffer = io.BytesIO()
    torch.save(params, buffer)
    return buffer.getvalue()


def deserialize_parameters(data: bytes) -> dict[str, Any]:
    """Deserialize model parameters from bytes."""
    buffer = io.BytesIO(data)
    return torch.load(buffer, weights_only=True)
