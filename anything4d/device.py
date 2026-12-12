"""Compute device selection. On a CUDA machine every helper returns exactly what the code used before
("cuda", torch.cuda.empty_cache, autocast on "cuda"); elsewhere it falls back to Apple MPS, then CPU.
Set A4D_DEVICE (cuda / mps / cpu) to override."""
import os

import torch


def default_device() -> str:
    env = os.environ.get("A4D_DEVICE")
    if env:
        return env
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def autocast_device_type() -> str:
    """device_type for torch.autocast on the default device."""
    return torch.device(default_device()).type


def empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
