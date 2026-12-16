"""Full-ROI inference for both models (always ends in a 3D probability volume).

* 3D Res U-Net: sliding window over the whole ROI with 50% overlap and Gaussian
  importance weighting of overlapping windows (Art. 8 Sec. III-D-1 uses sliding-window
  inference with 128^3 windows; here the window equals the 96^3 training patch).
* 2.5D U-Net3+: every axial slice z is predicted from ``[z-1, z, z+1]`` and the slice
  predictions are stacked back into a 3D volume (Art. 11 Sec. 3.1).

Both return the stone probability ``(Z, Y, X)`` as float32 NumPy, with the symmetric
padding removed (``pad_info``), so metrics are computed on the original ROI only.
"""

from __future__ import annotations

import math
import time
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data.dataset_25d import volume_to_slabs
from src.data.preprocessing import PadInfo
from src.training.metrics import compute_roi_metrics


def _model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _as_zyx(volume: torch.Tensor | np.ndarray) -> torch.Tensor:
    vol = torch.as_tensor(np.asarray(volume) if isinstance(volume, np.ndarray) else volume)
    while vol.ndim > 3 and vol.shape[0] == 1:
        vol = vol[0]
    if vol.ndim != 3:
        raise ValueError(f"Expected a (Z, Y, X) volume, got shape {tuple(vol.shape)}")
    return vol.float()


def _main_output(out: torch.Tensor | Sequence[torch.Tensor]) -> torch.Tensor:
    return out if isinstance(out, torch.Tensor) else out[0]


def _crop(prob: torch.Tensor, pad_info: PadInfo | None) -> np.ndarray:
    arr = prob.float().cpu().numpy()
    return np.ascontiguousarray(pad_info.crop(arr)) if pad_info is not None else arr


def window_starts(dim: int, patch: int, overlap: float) -> list[int]:
    """Evenly spaced window starts covering ``[0, dim)``; step <= ``patch * (1 - overlap)``."""
    if dim <= patch:
        return [0]
    step = max(1, int(patch * (1.0 - overlap)))
    n = math.ceil((dim - patch) / step) + 1
    return sorted({int(round(i * (dim - patch) / (n - 1))) for i in range(n)})


def gaussian_importance_map(patch_size: Sequence[int], sigma_scale: float = 1.0 / 8, device: Any = "cpu") -> torch.Tensor:
    """Separable Gaussian centred in the patch, max = 1 (window centres trusted more than borders)."""
    weight = torch.ones((), device=device)
    for axis, p in enumerate(patch_size):
        coords = torch.arange(p, device=device, dtype=torch.float32) - (p - 1) / 2.0
        g = torch.exp(-(coords**2) / (2 * (p * sigma_scale) ** 2))
        shape = [1] * len(patch_size)
        shape[axis] = p
        weight = weight * g.view(shape)
    weight = weight / weight.max()
    return weight.clamp_min(1e-4)


@torch.no_grad()
def predict_roi_3d_sliding_window(
    model: nn.Module,
    volume_zyx: torch.Tensor | np.ndarray,
    patch_size: Sequence[int] = (96, 96, 96),
    overlap: float = 0.5,
    use_gaussian: bool = True,
    amp: bool = True,
    pad_info: PadInfo | None = None,
    sw_batch_size: int = 2,
) -> np.ndarray:
    """Stone probability ``(Z, Y, X)`` for a whole (already normalised) ROI.

    ``volume_zyx``: ``(Z, Y, X)`` or ``(1, Z, Y, X)`` as returned by
    ``KidneyStone3DEvalDataset`` (padded to >= ``patch_size``). If an axis is still
    smaller than the patch, it is padded with the volume minimum (= clipped air) and
    cropped back. ``pad_info`` (from the dataset) removes the dataset padding at the end.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    device = _model_device(model)
    vol = _as_zyx(volume_zyx).to(device)
    shape = tuple(vol.shape)
    patch = tuple(int(p) for p in patch_size)
    extra = [max(0, p - s) for p, s in zip(patch, shape)]
    if any(extra):
        pads = [v for e in reversed(extra) for v in (0, e)]
        vol = F.pad(vol[None, None], pads, value=float(vol.min()))[0, 0]
    full = tuple(vol.shape)

    weight = gaussian_importance_map(patch, device=device) if use_gaussian else torch.ones(patch, device=device)
    prob_acc = torch.zeros(full, device=device)
    weight_acc = torch.zeros(full, device=device)
    starts = [
        (z, y, x)
        for z in window_starts(full[0], patch[0], overlap)
        for y in window_starts(full[1], patch[1], overlap)
        for x in window_starts(full[2], patch[2], overlap)
    ]
    use_amp = amp and device.type == "cuda"
    for i in range(0, len(starts), sw_batch_size):
        chunk = starts[i : i + sw_batch_size]
        batch = torch.stack(
            [vol[z : z + patch[0], y : y + patch[1], x : x + patch[2]] for z, y, x in chunk]
        )[:, None]
        with torch.autocast(device.type, enabled=use_amp):
            logits = _main_output(model(batch))
        probs = torch.softmax(logits.float(), dim=1)[:, 1]
        for (z, y, x), p in zip(chunk, probs):
            region = (slice(z, z + patch[0]), slice(y, y + patch[1]), slice(x, x + patch[2]))
            prob_acc[region] += p * weight
            weight_acc[region] += weight
    prob = prob_acc / weight_acc
    prob = prob[: shape[0], : shape[1], : shape[2]]
    return _crop(prob, pad_info)


@torch.no_grad()
def predict_roi_25d_volume(
    model: nn.Module,
    volume_zyx: torch.Tensor | np.ndarray,
    batch_size: int = 16,
    amp: bool = True,
    pad_info: PadInfo | None = None,
) -> np.ndarray:
    """Stone probability ``(Z, Y, X)``: predict every slice from ``[z-1, z, z+1]`` and stack.

    ``volume_zyx``: ``(Z, Y', X')`` from ``KidneyStone25DEvalDataset`` (Y', X' divisible
    by 16). Edge slices use replication (``[0, 0, 1]``), as in training.
    """
    device = _model_device(model)
    slabs = volume_to_slabs(_as_zyx(volume_zyx))  # (Z, 3, Y, X)
    use_amp = amp and device.type == "cuda"
    out = []
    for chunk in slabs.split(batch_size):
        with torch.autocast(device.type, enabled=use_amp):
            logits = _main_output(model(chunk.to(device)))
        out.append(torch.softmax(logits.float(), dim=1)[:, 1])
    return _crop(torch.cat(out), pad_info)


def predict_sample(
    model: nn.Module,
    sample: dict[str, Any],
    kind: str,
    patch_size: Sequence[int] = (96, 96, 96),
    overlap: float = 0.5,
    amp: bool = True,
    batch_size_25d: int = 16,
) -> np.ndarray:
    """Dispatch on the model kind for one sample of an eval dataset."""
    if kind == "resunet3d":
        return predict_roi_3d_sliding_window(
            model, sample["image"], patch_size, overlap, True, amp, sample["pad_info"]
        )
    if kind == "unet3plus25d":
        return predict_roi_25d_volume(model, sample["image"], batch_size_25d, amp, sample["pad_info"])
    raise ValueError(f"Unknown model kind {kind!r}")


def roi_loss_terms(prob: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> dict[str, float]:
    """Sums for the full-ROI validation loss: binary CE over voxels and soft-Dice terms."""
    p = np.clip(prob.astype(np.float64), eps, 1.0 - eps)
    g = np.asarray(gt).astype(bool)
    ce = -(np.log(p[g]).sum() + np.log1p(-p[~g]).sum())
    return {
        "loss_ce_sum": float(ce),
        "loss_n_voxels": int(p.size),
        "loss_intersection": float(p[g].sum()),
        "loss_prob_sum": float(p.sum()),
        "loss_gt_sum": float(g.sum()),
    }


def validation_loss(rows: Sequence[dict[str, Any]], ce_weight: float = 1.0, dice_weight: float = 1.0,
                    smooth: float = 1e-5) -> dict[str, float]:
    """``ce_weight * CE + dice_weight * (1 - softDice)`` over the whole split, the same form as the
    training loss (CE averaged over voxels, Dice of the stone class pooled over all ROIs as
    ``batch_dice``). Used as the BucketAugment reward signal (Art. 8 Alg. 1)."""
    n = sum(r["loss_n_voxels"] for r in rows)
    ce = sum(r["loss_ce_sum"] for r in rows) / max(1, n)
    inter = sum(r["loss_intersection"] for r in rows)
    den = sum(r["loss_prob_sum"] + r["loss_gt_sum"] for r in rows)
    dice = 1.0 - (2.0 * inter + smooth) / (den + smooth)
    return {"loss": ce_weight * ce + dice_weight * dice, "ce": ce, "dice": dice}


def evaluate_model(
    model: nn.Module,
    dataset: Iterable[dict[str, Any]] | Any,
    kind: str,
    patch_size: Sequence[int] = (96, 96, 96),
    overlap: float = 0.5,
    threshold: float = 0.5,
    amp: bool = True,
    max_rois: int | None = None,
    verbose: bool = False,
    with_loss: bool = False,
    progress: str | None = None,
) -> list[dict[str, Any]]:
    """Run full-ROI 3D inference on an eval dataset and return per-ROI metric dicts.

    ``with_loss=True`` adds the sums needed for the validation loss (``loss_*`` keys,
    see ``roi_loss_terms`` / ``validation_loss``). ``progress="<label>"`` prints a short progress line
    at 25 / 50 / 75 % of the ROIs (``verbose`` prints every ROI)."""
    was_training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    n = len(dataset) if max_rois is None else min(max_rois, len(dataset))
    try:
        t_start = time.time()
        for idx in range(n):
            sample = dataset[idx]
            prob = predict_sample(model, sample, kind, patch_size, overlap, amp)
            gt = sample["pad_info"].crop(sample["mask"].numpy())
            row = {"patient_id": sample["patient_id"], "side": sample["side"]}
            row.update(compute_roi_metrics(prob >= threshold, gt))
            if with_loss:
                row.update(roi_loss_terms(prob, gt))
            rows.append(row)
            if verbose:
                print(f"  [{idx + 1}/{n}] {row['patient_id']}_{row['side']} dice={row['dice']:.4f}", flush=True)
            elif progress and n >= 8 and idx + 1 in {round(n * q) for q in (0.25, 0.5, 0.75)}:
                elapsed = time.time() - t_start
                print(f"  {progress} {idx + 1}/{n} ROI | {elapsed:.0f} s, ~{elapsed / (idx + 1) * (n - idx - 1):.0f} s left",
                      flush=True)
    finally:
        model.train(was_training)
    return rows
