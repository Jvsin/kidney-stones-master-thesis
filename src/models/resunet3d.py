"""3D Res U-Net for patch-based kidney stone segmentation.

References (thesis numbering):
* Art. 8, Sec. III-D-1 - patch-based 3D U-Net training on 96^3 patches;
* Art. 3, Sec. 3.3 / Table 1 - residual 3D U-Net encoder/decoder layout
  (reference provided in the specification; not verified against the PDF here).

Layout (default ``channels=(24, 48, 96, 192, 320)``)::

    96^3 x24 -> 48^3 x48 -> 24^3 x96 -> 12^3 x192 -> 6^3 x320 (bottleneck)
       |           |           |            |
       +-----------+-----------+------------+---- skip connections (concat)

Each block: ``Conv3d 3x3x3 -> Norm -> LeakyReLU(0.1) -> Conv3d 3x3x3 -> Norm`` plus a
``1x1x1`` projection shortcut (when channels/stride change), followed by LeakyReLU.
Down-sampling = stride-2 first convolution of the block; up-sampling = transposed
convolution 2x2x2.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


def _norm3d(kind: str, channels: int) -> nn.Module:
    if kind == "instance":
        return nn.InstanceNorm3d(channels, affine=True)
    if kind == "batch":
        return nn.BatchNorm3d(channels)
    raise ValueError(f"norm must be 'instance' or 'batch', got {kind!r}")


class ResidualBlock3D(nn.Module):
    """Two 3x3x3 convolutions with a residual (``1x1x1`` projection) shortcut."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, norm: str = "instance", negative_slope: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = _norm3d(norm, out_ch)
        self.act = nn.LeakyReLU(negative_slope, inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = _norm3d(norm, out_ch)
        if in_ch != out_ch or stride != 1:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False), _norm3d(norm, out_ch)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class ResUNet3D(nn.Module):
    """``(B, in_channels, D, H, W)`` -> logits ``(B, num_classes, D, H, W)``.

    D, H, W must be divisible by ``2 ** (len(channels) - 1)`` (16 by default; 96 is fine).
    The default width fits ``batch_size=2`` with AMP in 8 GB VRAM; reduce ``channels``
    (e.g. ``(16, 32, 64, 128, 256)``) if memory runs out.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        channels: Sequence[int] = (24, 48, 96, 192, 320),
        norm: str = "instance",
        negative_slope: float = 0.1,
    ) -> None:
        super().__init__()
        channels = [int(c) for c in channels]
        if len(channels) < 2:
            raise ValueError("channels needs at least 2 levels")
        self.channels = channels
        self.divisor = 2 ** (len(channels) - 1)
        kw = dict(norm=norm, negative_slope=negative_slope)

        self.encoders = nn.ModuleList([ResidualBlock3D(in_channels, channels[0], 1, **kw)])
        for prev, cur in zip(channels[:-1], channels[1:]):
            self.encoders.append(ResidualBlock3D(prev, cur, 2, **kw))  # last one = bottleneck

        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level in range(len(channels) - 2, -1, -1):
            self.upsamples.append(nn.ConvTranspose3d(channels[level + 1], channels[level], 2, stride=2, bias=False))
            self.decoders.append(ResidualBlock3D(2 * channels[level], channels[level], 1, **kw))
        self.head = nn.Conv3d(channels[0], num_classes, 1)
        _init_weights(self, negative_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if any(s % self.divisor for s in x.shape[2:]):
            raise ValueError(f"Spatial size {tuple(x.shape[2:])} must be divisible by {self.divisor}")
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
        x = skips.pop()  # bottleneck
        for upsample, decoder in zip(self.upsamples, self.decoders):
            x = decoder(torch.cat([upsample(x), skips.pop()], dim=1))
        return self.head(x)


def _init_weights(module: nn.Module, negative_slope: float) -> None:
    """He (Kaiming) initialisation matched to LeakyReLU."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            nn.init.kaiming_normal_(m.weight, a=negative_slope, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
