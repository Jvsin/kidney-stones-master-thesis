"""Datasets for the patch-based 3D Res U-Net (96^3 patches, Art. 8 Sec. III-D-1; Art. 4 Sec. 5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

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


def _as_triple(value: int | Sequence[int], name: str, minimum: int = 1) -> tuple[int, int, int]:
    triple = (int(value),) * 3 if isinstance(value, int) else tuple(int(v) for v in value)
    if len(triple) != 3 or min(triple) < minimum:
        raise ValueError(f"{name} must be an int or 3 ints >= {minimum}, got {value}")
    return triple  # type: ignore[return-value]


class KidneyStone3DTrainDataset(WorkerRngMixin, Dataset):
    """Random 3D patches with stone-centred oversampling.

    * with probability ``fg_prob``: a positive ROI, patch centred on a random cached
      stone voxel shifted by ``U[-jitter, jitter]`` per axis (the voxel always stays
      inside the patch, also after clamping to the volume borders);
    * otherwise: any ROI (healthy ones included) and a uniformly random patch.

    ROIs smaller than ``patch_size`` are padded symmetrically (-1024 HU / 0) on the
    fly - only the patch region is read from the memory-mapped file.
    ``__len__`` = ``samples_per_epoch``; the index is ignored, sampling is random.
    """

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        split: str = "train",
        patch_size: int | Sequence[int] = (96, 96, 96),
        samples_per_epoch: int = 1000,
        fg_prob: float = 0.65,
        jitter: int | Sequence[int] = 32,
        norm_mode: str = "minmax",
        transform: Transform | None = None,
        max_cached_coords: int = 2000,
        seed: int = 0,
        stats_cache: str | Path | None = None,
        preload: bool = False,
    ) -> None:
        check_transform_split(split, transform)
        self.patch_size = _as_triple(patch_size, "patch_size")
        self.jitter = _as_triple(jitter, "jitter", minimum=0)
        for size, jit in zip(self.patch_size, self.jitter):
            if jit > size - 1 - size // 2:
                raise ValueError(f"jitter {jit} would push the stone voxel out of a patch of size {size}")
        if not 0.0 <= fg_prob <= 1.0:
            raise ValueError("fg_prob must be in [0, 1]")
        if samples_per_epoch <= 0:
            raise ValueError("samples_per_epoch must be > 0")

        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        manifest = load_manifest(self.manifest_path)
        self.split = split
        self.records = get_split_records(manifest, split)
        if not self.records:
            raise ValueError(f"Split {split!r} is empty")
        self.samples_per_epoch = int(samples_per_epoch)
        self.fg_prob = float(fg_prob)
        self.norm_mode = norm_mode
        self.stats = resolve_norm_stats(norm_mode, manifest, self.root, stats_cache)
        self.transform = transform
        self.store = RoiStore(self.records, self.root, preload=preload)
        self.pad_infos = [compute_symmetric_pad(self.store.shape(i), self.patch_size) for i in range(len(self.records))]

        # Cache up to `max_cached_coords` random stone voxel coordinates (Z, Y, X) per positive ROI.
        rng = np.random.default_rng(seed)
        self.positive_indices: list[int] = []
        self.stone_coords: dict[int, np.ndarray] = {}
        for index, record in enumerate(self.records):
            if not record.get("has_stone", False):
                continue
            _, mask = self.store.get(index)
            coords = np.argwhere(np.asarray(mask) == STONE_LABEL)
            if coords.size == 0:
                continue
            if len(coords) > max_cached_coords:
                coords = coords[rng.choice(len(coords), size=max_cached_coords, replace=False)]
            self.stone_coords[index] = coords.astype(np.int32)
            self.positive_indices.append(index)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _sample_window(self, rng: np.random.Generator) -> tuple[int, np.ndarray, bool]:
        """Return (roi index, patch start in ORIGINAL coords, foreground-sampled flag)."""
        size = np.array(self.patch_size)
        if self.positive_indices and rng.random() < self.fg_prob:
            index = int(self.positive_indices[rng.integers(len(self.positive_indices))])
            coords = self.stone_coords[index]
            voxel = coords[rng.integers(len(coords))]
            pad_info = self.pad_infos[index]
            before = np.array([b for b, _ in pad_info.pad_width])
            padded = np.array(pad_info.padded_shape)
            offset = rng.integers(-np.array(self.jitter), np.array(self.jitter) + 1)
            start_padded = voxel + before + offset - size // 2
            start_padded = np.clip(start_padded, 0, padded - size)
            return index, start_padded - before, True

        index = int(rng.integers(len(self.records)))
        pad_info = self.pad_infos[index]
        before = np.array([b for b, _ in pad_info.pad_width])
        padded = np.array(pad_info.padded_shape)
        start_padded = rng.integers(0, padded - size + 1)
        return index, start_padded - before, False

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = self._get_rng()
        index, start, fg_sampled = self._sample_window(rng)
        image_hu, raw_mask = self.store.get(index)
        image = extract_region(image_hu, start, self.patch_size, PAD_VALUE_HU, np.float32)
        mask = extract_region(raw_mask, start, self.patch_size, PAD_VALUE_MASK, np.uint8)
        image = normalize(image, self.norm_mode, self.stats)  # clip [-200, 1000] + normalise
        mask = (mask == STONE_LABEL).astype(np.int64)
        record = self.records[index]
        sample: dict[str, Any] = {
            "image": torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0),  # (1, D, H, W)
            "mask": torch.from_numpy(mask),  # (D, H, W)
            "patient_id": str(record["patient_id"]),
            "side": str(record["side"]),
            "has_stone": bool(record["has_stone"]),  # ROI-level label from the manifest
            "patch_has_stone": bool(mask.any()),
            "fg_sampled": fg_sampled,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


class KidneyStone3DEvalDataset(Dataset):
    """Full ROI volumes (no augmentation, no random cropping) for 3D sliding-window inference.

    ``pad_info.crop(prediction)`` removes the symmetric padding so that metrics are
    computed on the original ``orig_shape`` (Z, Y, X) only.
    """

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        split: str = "val",
        min_shape: int | Sequence[int] = (96, 96, 96),
        norm_mode: str = "minmax",
        stats_cache: str | Path | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        manifest = load_manifest(self.manifest_path)
        self.split = split
        self.records = get_split_records(manifest, split)
        self.min_shape = _as_triple(min_shape, "min_shape")
        self.norm_mode = norm_mode
        self.stats = resolve_norm_stats(norm_mode, manifest, self.root, stats_cache)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        roi = preprocess_roi(record, self.root, self.norm_mode, self.stats, self.min_shape)
        return {
            "image": torch.from_numpy(roi.image).unsqueeze(0),  # (1, Z', Y', X')
            "mask": torch.from_numpy(roi.mask),  # (Z', Y', X')
            "orig_shape": roi.pad_info.original_shape,
            "pad_info": roi.pad_info,
            "patient_id": str(record["patient_id"]),
            "side": str(record["side"]),
            "has_stone": bool(record["has_stone"]),
            "stone_voxels_in_roi": int(record["stone_voxels_in_roi"]),
        }
