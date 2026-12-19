"""2.5D U-Net3+ (UNet 3+, Huang et al., ICASSP 2020) with full-scale skip connections.

References (thesis numbering):
* Art. 2 (KSSD2025), Sec. II-D - U-Net3+ [Huang et al. 2020] for kidney stones on axial CT slices.
  Checked against the PDF (2026-12-17): Art. 2 uses a LIGHTER variant of all its models (filters
  16-32-64-128 + 256 bottleneck, BatchNorm, Dropout 0.1-0.3, sigmoid output, Dice loss, Adam 1e-3,
  batch 16, 150 epochs, ~670 positive-only training slices per fold). Here: the original U-Net3+
  widths (32..512), InstanceNorm, no Dropout, 2-class softmax, Dice + CE - the same conventions as
  the 3D Res U-Net (own choice, to be stated in the thesis; docs/problemy_trening.md D18);
* Art. 11, Sec. 3.1 / Fig. 3 - the idea of 3 adjacent axial slices [z-1, z, z+1] (there: input of the
  2.5D image-translation module; its segmentation network is a 3D nnU-Net trained 100 epochs, so
  Art. 11 is the source of the input idea only, not of the training settings);
* Art. 15, Sec. IV-A - 192x192 input size.

Encoder ``E1..E5`` (``base_channels=32`` -> ``[32, 64, 128, 256, 512]``), each level two
``Conv3x3 -> Norm -> Act``. Every decoder node ``D4..D1`` aggregates feature maps from
ALL scales (full-scale skip connections):

* shallower encoder maps ``E_i`` (i < k): max-pooled down to the scale of ``D_k``,
* the same-scale encoder map ``E_k``: used directly,
* deeper decoder maps ``D_j`` (j > k) and ``E5``: bilinearly up-sampled,

each passed through ``Conv3x3 -> cat_channels`` (32); the 5 maps are concatenated
(``up_channels = 5 * 32 = 160``) and fused by ``Conv3x3 -> Norm -> Act``.

Optional deep supervision (Huang et al.): side outputs from ``D1..D4`` and ``E5``,
up-sampled to the input size; returned as a list (main output first) in training mode
only. The classification-guided module (CGM) of the original paper is not included.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.resunet3d import _init_weights


def _norm2d(kind: str, channels: int) -> nn.Module:
    if kind == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    raise ValueError(f"norm must be 'instance' or 'batch', got {kind!r}")


def _act(kind: str, negative_slope: float) -> nn.Module:
    if kind == "leakyrelu":
        return nn.LeakyReLU(negative_slope, inplace=True)
    if kind == "relu":
        return nn.ReLU(inplace=True)
    raise ValueError(f"act must be 'leakyrelu' or 'relu', got {kind!r}")


class ConvNormAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, norm: str, act: str, negative_slope: float):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), _norm2d(norm, out_ch), _act(act, negative_slope)
        )


class UNet3Plus25D(nn.Module):
    """``(B, in_channels, H, W)`` -> logits ``(B, num_classes, H, W)``; H, W divisible by 16.

    ``norm="instance", act="leakyrelu"`` (default) or ``norm="batch", act="relu"`` as in
    the original U-Net3+.
    """

    LEVELS = 5

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_channels: int = 32,
        cat_channels: int = 32,
        norm: str = "instance",
        act: str = "leakyrelu",
        negative_slope: float = 0.1,
        deep_supervision: bool = False,
    ) -> None:
        super().__init__()
        filters = [base_channels * 2**i for i in range(self.LEVELS)]  # [32, 64, 128, 256, 512]
        self.filters = filters
        self.cat_channels = cat_channels
        self.up_channels = cat_channels * self.LEVELS  # 160
        self.deep_supervision = deep_supervision
        self.divisor = 2 ** (self.LEVELS - 1)
        kw = dict(norm=norm, act=act, negative_slope=negative_slope)

        self.encoders = nn.ModuleList()
        prev = in_channels
        for f in filters:
            self.encoders.append(nn.Sequential(ConvNormAct(prev, f, **kw), ConvNormAct(f, f, **kw)))
            prev = f

        # decoder node k (1-based level, 4..1) receives from source level s (1..5):
        #   s < k : E_s pooled by 2^(k-s); s == k : E_k; s > k : D_s (or E5) up-sampled by 2^(s-k)
        self.branch_convs = nn.ModuleDict()
        for k in range(self.LEVELS - 1, 0, -1):
            for s in range(1, self.LEVELS + 1):
                in_ch = filters[s - 1] if (s <= k or s == self.LEVELS) else self.up_channels
                self.branch_convs[f"{k}_{s}"] = ConvNormAct(in_ch, cat_channels, **kw)
        self.fuse = nn.ModuleDict(
            {str(k): ConvNormAct(self.up_channels, self.up_channels, **kw) for k in range(self.LEVELS - 1, 0, -1)}
        )
        self.head = nn.Conv2d(self.up_channels, num_classes, 3, padding=1)
        if deep_supervision:
            # side outputs for D2, D3, D4 (160 ch) and E5 (filters[-1] ch)
            self.side_heads = nn.ModuleList(
                [nn.Conv2d(self.up_channels, num_classes, 3, padding=1) for _ in range(self.LEVELS - 2)]
                + [nn.Conv2d(filters[-1], num_classes, 3, padding=1)]
            )
        _init_weights(self, negative_slope)

    @staticmethod
    def _resize(x: torch.Tensor, factor_log2: int) -> torch.Tensor:
        if factor_log2 > 0:  # down-sample (shallower encoder map)
            k = 2**factor_log2
            return F.max_pool2d(x, kernel_size=k, stride=k)
        if factor_log2 < 0:  # up-sample (deeper map)
            return F.interpolate(x, scale_factor=2 ** (-factor_log2), mode="bilinear", align_corners=False)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        if any(s % self.divisor for s in x.shape[2:]):
            raise ValueError(f"Spatial size {tuple(x.shape[2:])} must be divisible by {self.divisor}")
        size = x.shape[2:]
        enc: list[torch.Tensor] = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x if i == 0 else F.max_pool2d(x, 2))
            enc.append(x)  # enc[s-1] = E_s

        dec: dict[int, torch.Tensor] = {self.LEVELS: enc[-1]}  # D5 := E5
        for k in range(self.LEVELS - 1, 0, -1):
            branches = []
            for s in range(1, self.LEVELS + 1):
                source = enc[s - 1] if s <= k else dec[s]
                branches.append(self.branch_convs[f"{k}_{s}"](self._resize(source, k - s)))
            dec[k] = self.fuse[str(k)](torch.cat(branches, dim=1))

        main = self.head(dec[1])
        if not (self.deep_supervision and self.training):
            return main
        sides = [dec[2], dec[3], dec[4], dec[5]]
        outputs = [main]
        for head, feat in zip(self.side_heads, sides):
            outputs.append(F.interpolate(head(feat), size=size, mode="bilinear", align_corners=False))
        return outputs
