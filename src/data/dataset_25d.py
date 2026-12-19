"""Datasets for the 2.5D U-Net3+: input = 3 adjacent axial slices [z-1, z, z+1] (3x192x192),
target = mask of the central slice z (Z-continuity: Art. 11 Sec. 3.1 / Fig. 3; 192x192: Art. 15 Sec. IV-A)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.common import (
    RoiStore,
    WorkerRngMixin,
    check_transform_split,
    extract_region,
    resolve_norm_stats,
)
from src.data.preprocessing import (
    DEFAULT_MANIFEST,
    PAD_VALUE_HU,
    PAD_VALUE_MASK,
    STONE_LABEL,
    compute_symmetric_pad,
    get_split_records,
    load_manifest,
    normalize,
    preprocess_roi,
)

Transform = Callable[[dict[str, Any]], dict[str, Any]]


def slab_indices(z: int, depth: int) -> list[int]:
    """``[z-1, z, z+1]`` with edge replication at the first/last slice."""
    if not 0 <= z < depth:
        raise IndexError(f"z={z} outside [0, {depth})")
    return [max(0, z - 1), z, min(depth - 1, z + 1)]


def volume_to_slabs(volume: torch.Tensor) -> torch.Tensor:
    """``(Z, Y, X)`` -> ``(Z, 3, Y, X)``: one 2.5D input per axial slice (for inference)."""
    if volume.ndim != 3:
        raise ValueError(f"Expected (Z, Y, X), got {tuple(volume.shape)}")
    depth = volume.shape[0]
    z = torch.arange(depth)
    index = torch.stack([(z - 1).clamp(min=0), z, (z + 1).clamp(max=depth - 1)], dim=1)
    return volume[index]


class KidneyStone25DTrainDataset(WorkerRngMixin, Dataset):
    """Slice-level dataset: a fresh random subset of positive and negative slices every epoch.

    * ``positive_slices``: (roi, z) with >= 1 stone pixel on slice z,
    * ``negative_slices``: all remaining slices of the split (healthy ROIs included),
    * ``resample_epoch(seed)`` - call it at the start of every epoch:

      - ``slices_per_epoch=None``: ALL positives + ``round(neg_to_pos_ratio * n_pos)`` negatives,
      - ``slices_per_epoch=S`` (default 4000, decision D18): ``round(S / (1 + neg_to_pos_ratio))``
        positives (e.g. 1600) + ``neg_to_pos_ratio`` times as many negatives (2400), each drawn
        without replacement. The 1 : 1.5 ratio is kept; the epoch has a fixed length, the same
        500 optimizer steps (batch 8) as the 3D model (1000 patches / batch 2), whatever the dataset
        size. If a split has fewer slices, all of them are used.

    XY smaller than ``crop_size`` is padded symmetrically (-1024 HU / 0); larger XY
    (~5% ROIs) is cropped around a random stone pixel of slice z with ``U[-jitter, jitter]``
    shift (positives) or at a random position (negatives).
    """

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        split: str = "train",
        crop_size: tuple[int, int] = (192, 192),
        neg_to_pos_ratio: float = 1.5,
        jitter: int = 24,
        norm_mode: str = "minmax",
        transform: Transform | None = None,
        seed: int = 0,
        stats_cache: str | Path | None = None,
        preload: bool = False,
        slices_per_epoch: int | None = 4000,
    ) -> None:
        check_transform_split(split, transform)
        if slices_per_epoch is not None and slices_per_epoch <= 0:
            raise ValueError("slices_per_epoch must be > 0 (None = all positive slices)")
        self.slices_per_epoch = slices_per_epoch
        self.crop_size = (int(crop_size[0]), int(crop_size[1]))
        if min(self.crop_size) <= 0:
            raise ValueError("crop_size must be positive")
        self.jitter = int(jitter)
        if self.jitter < 0 or any(self.jitter > s - 1 - s // 2 for s in self.crop_size):
            raise ValueError(f"jitter {jitter} would push the stone pixel out of a {self.crop_size} crop")
        if neg_to_pos_ratio < 0:
            raise ValueError("neg_to_pos_ratio must be >= 0")

        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        manifest = load_manifest(self.manifest_path)
        self.split = split
        self.records = get_split_records(manifest, split)
        if not self.records:
            raise ValueError(f"Split {split!r} is empty")
        self.neg_to_pos_ratio = float(neg_to_pos_ratio)
        self.norm_mode = norm_mode
        self.stats = resolve_norm_stats(norm_mode, manifest, self.root, stats_cache)
        self.transform = transform
        self.store = RoiStore(self.records, self.root, preload=preload)
        # Pad only Y/X (min Z = 1 -> never padded).
        self.pad_infos = [
            compute_symmetric_pad(self.store.shape(i), (1, *self.crop_size)) for i in range(len(self.records))
        ]

        positives: list[tuple[int, int]] = []
        negatives: list[tuple[int, int]] = []
        for index, record in enumerate(self.records):
            depth = self.store.shape(index)[0]
            if record.get("has_stone", False):
                _, mask = self.store.get(index)
                per_slice = (np.asarray(mask) == STONE_LABEL).sum(axis=(1, 2))
            else:
                per_slice = np.zeros(depth, dtype=np.int64)
            for z in range(depth):
                (positives if per_slice[z] > 0 else negatives).append((index, z))
        self.positive_slices = positives
        self.negative_slices = negatives
        self.samples: list[tuple[int, int, bool]] = []
        self.resample_epoch(seed)

    def resample_epoch(self, seed: int) -> None:
        """Draw the slices of one epoch (deterministic for ``seed``); see the class docstring."""
        rng = np.random.default_rng(seed)
        n_all_pos = len(self.positive_slices)
        if self.slices_per_epoch is None:
            n_pos = n_all_pos
        else:
            n_pos = min(n_all_pos, int(round(self.slices_per_epoch / (1.0 + self.neg_to_pos_ratio))))
        n_neg = min(int(round(self.neg_to_pos_ratio * n_pos)), len(self.negative_slices))
        if n_pos == n_all_pos:
            pos = range(n_all_pos)
        else:
            pos = sorted(rng.choice(n_all_pos, size=n_pos, replace=False))
        chosen = rng.choice(len(self.negative_slices), size=n_neg, replace=False) if n_neg else []
        self.samples = [(*self.positive_slices[k], True) for k in pos]
        self.samples += [(*self.negative_slices[k], False) for k in sorted(chosen)]

    def __len__(self) -> int:
        return len(self.samples)

    def _crop_start(self, index: int, center_mask: np.ndarray, positive: bool, rng: np.random.Generator) -> np.ndarray:
        """Crop start (Y, X) in ORIGINAL coords (negative = symmetric padding)."""
        pad_info = self.pad_infos[index]
        before = np.array([pad_info.pad_width[1][0], pad_info.pad_width[2][0]])
        padded = np.array(pad_info.padded_shape[1:])
        size = np.array(self.crop_size)
        if np.all(padded == size):
            return -before
        if positive:
            pixels = np.argwhere(center_mask == STONE_LABEL)
            pixel = pixels[rng.integers(len(pixels))]
            offset = rng.integers(-self.jitter, self.jitter + 1, size=2)
            start_padded = pixel + before + offset - size // 2
        else:
            start_padded = rng.integers(0, padded - size + 1)
        return np.clip(start_padded, 0, padded - size) - before

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = self._get_rng()
        index, z, positive = self.samples[idx]
        image_hu, raw_mask = self.store.get(index)
        zs = slab_indices(z, image_hu.shape[0])
        slab_hu = np.asarray(image_hu[zs])  # (3, Y, X)
        center_mask = np.asarray(raw_mask[z])  # (Y, X)
        sy, sx = self._crop_start(index, center_mask, positive, rng)
        cy, cx = self.crop_size
        image = extract_region(slab_hu, (0, sy, sx), (3, cy, cx), PAD_VALUE_HU, np.float32)
        mask = extract_region(center_mask, (sy, sx), (cy, cx), PAD_VALUE_MASK, np.uint8)
        image = normalize(image, self.norm_mode, self.stats)
        mask = (mask == STONE_LABEL).astype(np.int64)
        record = self.records[index]
        sample: dict[str, Any] = {
            "image": torch.from_numpy(np.ascontiguousarray(image)),  # (3, H, W)
            "mask": torch.from_numpy(mask),  # (H, W) - central slice z
            "patient_id": str(record["patient_id"]),
            "side": str(record["side"]),
            "z": int(z),
            "has_stone": bool(record["has_stone"]),  # ROI-level
            "slice_has_stone": bool(positive),
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


class KidneyStone25DEvalDataset(Dataset):
    """Full ROI volumes for slice-by-slice 2.5D inference (no augmentation, no cropping).

    Y/X are padded symmetrically to ``max(min_xy, ceil(dim / divisor) * divisor)`` so
    every encoder down-sampling stage divides evenly; larger ROIs are never cropped.
    Inference: ``volume_to_slabs(sample["image"])`` -> ``(Z, 3, Y', X')``, predict, stack
    to ``(Z, Y', X')`` and ``pad_info.crop(...)`` -> ``orig_shape`` (Z, Y, X).
    """

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        split: str = "val",
        min_xy: int = 192,
        divisor: int = 16,
        norm_mode: str = "minmax",
        stats_cache: str | Path | None = None,
    ) -> None:
        if divisor <= 0 or min_xy <= 0 or min_xy % divisor:
            raise ValueError("min_xy and divisor must be positive and min_xy divisible by divisor")
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        manifest = load_manifest(self.manifest_path)
        self.split = split
        self.records = get_split_records(manifest, split)
        self.min_xy = int(min_xy)
        self.divisor = int(divisor)
        self.norm_mode = norm_mode
        self.stats = resolve_norm_stats(norm_mode, manifest, self.root, stats_cache)

    def __len__(self) -> int:
        return len(self.records)

    def target_xy(self, y: int, x: int) -> tuple[int, int]:
        def fit(dim: int) -> int:
            return max(self.min_xy, math.ceil(dim / self.divisor) * self.divisor)

        return fit(y), fit(x)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        x, y, _ = record["roi_shape"]
        ty, tx = self.target_xy(int(y), int(x))
        roi = preprocess_roi(record, self.root, self.norm_mode, self.stats, (1, ty, tx))
        return {
            "image": torch.from_numpy(roi.image),  # (Z, Y', X') - use volume_to_slabs()
            "mask": torch.from_numpy(roi.mask),  # (Z, Y', X')
            "orig_shape": roi.pad_info.original_shape,
            "pad_info": roi.pad_info,
            "patient_id": str(record["patient_id"]),
            "side": str(record["side"]),
            "has_stone": bool(record["has_stone"]),
            "stone_voxels_in_roi": int(record["stone_voxels_in_roi"]),
        }
