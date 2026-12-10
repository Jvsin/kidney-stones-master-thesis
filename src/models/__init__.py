"""Segmentation models: 3D Res U-Net (patch-based) and 2.5D U-Net3+."""

from __future__ import annotations

from typing import Any

from torch import nn

from src.models.resunet3d import ResUNet3D
from src.models.unet3plus_25d import UNet3Plus25D

MODEL_KINDS = ("resunet3d", "unet3plus25d")


def build_model(kind: str, **kwargs: Any) -> nn.Module:
    """Factory used by the trainer and ``scripts/evaluate.py``."""
    if kind == "resunet3d":
        return ResUNet3D(**kwargs)
    if kind == "unet3plus25d":
        return UNet3Plus25D(**kwargs)
    raise ValueError(f"model must be one of {MODEL_KINDS}, got {kind!r}")


__all__ = ["MODEL_KINDS", "ResUNet3D", "UNet3Plus25D", "build_model"]
