"""Loss functions on 2-channel logits (background, stone).

* ``SegmentationLoss`` = ``ce_weight * CE + dice_weight * SoftDice`` - compound loss used for
  stone segmentation in Art. 8 Sec. III-D-1, Art. 15 Sec. III-D (and Art. 3 Sec. 3.4, as
  given in the specification). CE gives a per-voxel signal, Dice counters the extreme
  class imbalance (stone ~0.05% of ROI voxels).
* ``consistency_kl_loss`` - KL divergence between softmax predictions of two transformed
  views, Art. 15 Sec. III-A-2, Eq. 3 (prepared for Variant C).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class SoftDiceLoss(nn.Module):
    """``1 - (2 * sum(p*g) + smooth) / (sum(p) + sum(g) + smooth)`` on softmax probabilities.

    * ``foreground_only=True``: only the stone channel (class 1) - background Dice would
      be ~1 always and dilute the signal;
    * ``batch_dice=True``: sums over the whole batch at once (one Dice per batch, as in
      nnU-Net), so a patch without a stone does not produce an unstable 0/0 term.
    """

    def __init__(self, foreground_only: bool = True, batch_dice: bool = True, smooth: float = 1e-5):
        super().__init__()
        self.foreground_only = foreground_only
        self.batch_dice = batch_dice
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = torch.softmax(logits.float(), dim=1)
        onehot = F.one_hot(target.long(), num_classes).movedim(-1, 1).to(probs.dtype)
        if self.foreground_only:
            probs, onehot = probs[:, 1:], onehot[:, 1:]
        dims = (0, *range(2, probs.ndim)) if self.batch_dice else tuple(range(2, probs.ndim))
        intersection = (probs * onehot).sum(dims)
        denominator = probs.sum(dims) + onehot.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


class SegmentationLoss(nn.Module):
    """``ce_weight * CrossEntropy + dice_weight * SoftDice``.

    Accepts a single logits tensor or a list (deep supervision: main output first, all
    already at full resolution); list terms are averaged with ``ds_weights`` (equal by
    default, as in U-Net3+). ``forward`` returns ``(total, {"ce": ..., "dice": ...})``.
    """

    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1e-5,
        ds_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss()
        self.dice = SoftDiceLoss(foreground_only=True, batch_dice=True, smooth=smooth)
        self.ds_weights = list(ds_weights) if ds_weights is not None else None

    def _single(self, logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.ce(logits.float(), target.long()), self.dice(logits, target)

    def forward(
        self, logits: torch.Tensor | Sequence[torch.Tensor], target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        outputs = [logits] if isinstance(logits, torch.Tensor) else list(logits)
        weights = self.ds_weights or [1.0] * len(outputs)
        if len(weights) != len(outputs):
            raise ValueError(f"{len(weights)} ds_weights for {len(outputs)} outputs")
        norm = float(sum(weights))
        ce_total = dice_total = 0.0
        for w, out in zip(weights, outputs):
            ce, dice = self._single(out, target)
            ce_total = ce_total + (w / norm) * ce
            dice_total = dice_total + (w / norm) * dice
        total = self.ce_weight * ce_total + self.dice_weight * dice_total
        return total, {"ce": float(ce_total.detach()), "dice": float(dice_total.detach())}


def consistency_kl_loss(logits1: torch.Tensor, logits2: torch.Tensor, detach_target: bool = False) -> torch.Tensor:
    """``D_KL( p(y | f(T1(x))) || p(y | f(T2(x))) )`` on softmax distributions (Art. 15 Eq. 3).

    Summed over classes, averaged over batch and voxels. Both inputs are logits of the
    same shape ``(B, C, ...)``; spatial transforms must be undone before calling (the
    two maps must be voxel-aligned). ``detach_target=True`` stops the gradient through
    the first (target) distribution.
    """
    if logits1.shape != logits2.shape:
        raise ValueError(f"Shape mismatch: {tuple(logits1.shape)} vs {tuple(logits2.shape)}")
    log_p = F.log_softmax(logits1.float(), dim=1)
    if detach_target:
        log_p = log_p.detach()
    log_q = F.log_softmax(logits2.float(), dim=1)
    kl = (log_p.exp() * (log_p - log_q)).sum(dim=1)  # (B, ...)
    return kl.mean()
