"""Helpers shared by the 3D and 2.5D datasets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.data.preprocessing import (
    NORM_MODES,
    NormStats,
    load_or_compute_global_stats,
    load_roi_zyx,
)


def extract_region(
    volume: np.ndarray,
    start: Sequence[int],
    size: Sequence[int],
    fill: float,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Copy ``volume[start:start+size]`` (any ndim); out-of-bounds parts get ``fill``.

    Works directly on memory-mapped / transposed views, so only the needed region is
    read. Negative ``start`` corresponds to the symmetric padding in front of an axis.
    """
    if not (len(start) == len(size) == volume.ndim):
        raise ValueError(f"start {start} / size {size} do not match ndim {volume.ndim}")
    out = np.full(tuple(int(s) for s in size), fill, dtype=dtype)
    src, dst = [], []
    for st, sz, dim in zip(start, size, volume.shape):
        st, sz = int(st), int(sz)
        lo, hi = max(st, 0), min(st + sz, dim)
        if hi <= lo:
            return out
        src.append(slice(lo, hi))
        dst.append(slice(lo - st, hi - st))
    out[tuple(dst)] = volume[tuple(src)]
    return out


class RoiStore:
    """Access to ``(Z, Y, X)`` image (raw HU) and raw label mask of each ROI.

    ``preload=False``: lazy memory-mapped views (low RAM, relies on OS page cache).
    ``preload=True``: contiguous int16/uint8 copies in RAM (train split ~2.1 GB CT +
    ~1 GB masks) - much faster for 2.5D slice sampling, since axial slices are
    strided in the (X, Y, Z) files on disk.
    """

    def __init__(self, records: Sequence[Mapping[str, Any]], root: Path, preload: bool = False):
        self.records = list(records)
        self.root = Path(root)
        self.preload = preload
        self._images: list[np.ndarray] | None = None
        self._masks: list[np.ndarray] | None = None
        if preload:
            self._images, self._masks = [], []
            for record in self.records:
                image, mask = load_roi_zyx(record, self.root)
                self._images.append(np.ascontiguousarray(image))
                self._masks.append(np.ascontiguousarray(mask))

    def __len__(self) -> int:
        return len(self.records)

    def get(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if self._images is not None and self._masks is not None:
            return self._images[index], self._masks[index]
        return load_roi_zyx(self.records[index], self.root)

    def shape(self, index: int) -> tuple[int, int, int]:
        x, y, z = self.records[index]["roi_shape"]
        return int(z), int(y), int(x)


class WorkerRngMixin:
    """Per-process NumPy generator seeded from ``torch.initial_seed()``.

    Each DataLoader worker gets a different torch seed (and a new one every epoch
    unless ``persistent_workers=True``, in which case the generator keeps advancing),
    so samples differ between workers and epochs, yet are reproducible after
    ``torch.manual_seed``.
    """

    _rng: np.random.Generator | None = None
    _rng_pid: int | None = None

    def _get_rng(self) -> np.random.Generator:
        pid = os.getpid()
        if self._rng is None or self._rng_pid != pid:
            self._rng = np.random.default_rng(torch.initial_seed() % (2**63))
            self._rng_pid = pid
        return self._rng

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_rng"] = None
        state["_rng_pid"] = None
        return state


def resolve_norm_stats(
    norm_mode: str,
    manifest: Mapping[str, Any],
    root: Path,
    stats_cache: str | Path | None,
) -> NormStats | None:
    """Train-split statistics for ``zscore_global`` (never computed from val/test)."""
    if norm_mode not in NORM_MODES:
        raise ValueError(f"norm_mode must be one of {NORM_MODES}, got {norm_mode!r}")
    if norm_mode != "zscore_global":
        return None
    cache = Path(stats_cache) if stats_cache is not None else root / "norm_stats_zscore_global_train.json"
    return load_or_compute_global_stats(manifest, root, cache)


def check_transform_split(split: str, transform: Any) -> None:
    """Augmentation is allowed on the training split only (Art. 7, Sec. 2.4)."""
    if transform is not None and split != "train":
        raise ValueError(f"Augmentation (transform) is only allowed for split='train', got {split!r}")


def collate_eval(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate for eval datasets: stacks tensors of equal shape, keeps metadata
    (``PadInfo``, shapes, ids) as plain lists. Use ``batch_size=1`` for full ROIs of
    different sizes."""
    out: dict[str, Any] = {}
    for key in batch[0]:
        values = [sample[key] for sample in batch]
        if isinstance(values[0], torch.Tensor):
            shapes = {tuple(v.shape) for v in values}
            if len(shapes) != 1:
                raise ValueError(f"Cannot stack {key!r} with shapes {shapes}; use batch_size=1")
            out[key] = torch.stack(values)
        else:
            out[key] = values
    return out
