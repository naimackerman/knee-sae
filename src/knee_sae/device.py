"""Device selection shared by extraction, training, and evaluation scripts."""

from __future__ import annotations

from contextlib import nullcontext

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve auto/cuda/mps/cpu into a torch.device."""
    requested = str(requested).lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested, but torch.backends.mps.is_available() is false.")
    return torch.device(requested)


def autocast_context(device: torch.device, enabled: bool = False):
    """Return a conservative autocast context for CUDA-only mixed precision."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def clear_memory(device: torch.device) -> None:
    """Release cached accelerator memory where supported."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()

