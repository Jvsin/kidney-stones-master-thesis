"""Preprocessing of the cleaned Guangzhou ROI dataset (``preprocessed_roi_sdt``).

Pure NumPy, no PyTorch: this module is shared by the 3D Res U-Net (96^3 patches)
and the 2.5D U-Net3+ (3x192x192 slabs) datasets.

Pipeline for a single ROI (order matters):

1. ``np.load(..., mmap_mode="r")`` and immediate transposition (X, Y, Z) -> (Z, Y, X).
2. Binary stone mask: ``(mask == 1)`` -> int64 {0 = background/kidney, 1 = stone}.
3. Symmetric padding to a minimal shape: CT with -1024 HU (*before* clipping),
   mask with 0.  ``PadInfo`` allows exact removal of the padding at evaluation.
4. HU window [-200, 1000] (Art. 4, Sec. 3, p. 2549) - keeps the full dynamic range
   of dense stones and of low-density uric acid stones (Art. 13, Fig. 2c).
5. Normalisation:
   * ``"minmax"`` (default): (x + 200) / 1200 -> [0, 1] (Art. 3 Sec. 3.2.1, Art. 8 Sec. III-D-1),
   * ``"zscore_global"``: (x - mean) / std with mean/std computed ONCE on the
     ``train`` split and cached in JSON (Art. 4 Sec. 3, Art. 15 Sec. IV-A).

Only the final files referenced by ``manifest.json`` are used; ``masks_backup_sdt/``
and ICZMP data are rejected explicitly.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import numpy as np

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
HU_MIN: float = -200.0
HU_MAX: float = 1000.0
HU_RANGE: float = HU_MAX - HU_MIN  # 1200.0
PAD_VALUE_HU: float = -1024.0
PAD_VALUE_MASK: int = 0

STONE_LABEL: int = 1  # 0 = background, 1 = stone, 2 = kidney in the source masks

SPLITS: tuple[str, ...] = ("train", "val", "test")
EXPECTED_SPLIT_SIZES: dict[str, int] = {"train": 346, "val": 74, "test": 75}
SPACING_XYZ_MM: tuple[float, float, float] = (0.75, 0.75, 1.25)
SPACING_ZYX_MM: tuple[float, float, float] = SPACING_XYZ_MM[::-1]

FORBIDDEN_PATH_PARTS: tuple[str, ...] = ("masks_backup_sdt", "iczmp", "czmp")

NormMode = Literal["minmax", "zscore_global"]
NORM_MODES: tuple[str, ...] = ("minmax", "zscore_global")

DEFAULT_ROOT = (
    Path(__file__).resolve().parents[2] / "datasets" / "chinese" / "preprocessed_roi_sdt"
)
DEFAULT_MANIFEST = DEFAULT_ROOT / "manifest.json"
DEFAULT_STATS_CACHE = DEFAULT_ROOT / "norm_stats_zscore_global_train.json"


# --------------------------------------------------------------------------- #
# Manifest handling and leakage guards
# --------------------------------------------------------------------------- #
def load_manifest(manifest_path: str | Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Load ``manifest.json`` and validate spacing, splits and patient disjointness."""
    manifest_path = Path(manifest_path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    spacing = tuple(float(v) for v in manifest["target_spacing_mm"])
    if not np.allclose(spacing, SPACING_XYZ_MM):
        raise ValueError(f"Unexpected spacing {spacing}, expected {SPACING_XYZ_MM}")

    unknown = {r["split"] for r in manifest["rois"]} - set(SPLITS)
    if unknown:
        raise ValueError(f"Unknown splits in manifest: {sorted(unknown)}")

    assert_no_patient_leakage(manifest["rois"])
    return manifest


def assert_no_patient_leakage(records: Iterable[Mapping[str, Any]]) -> None:
    """Raise if any patient (or ROI file) appears in more than one split (Art. 7, Sec. 2.4)."""
    splits_per_patient: dict[str, set[str]] = defaultdict(set)
    seen_files: dict[str, str] = {}
    for record in records:
        splits_per_patient[record["patient_id"]].add(record["split"])
        for key in ("image_npy", "mask_npy"):
            path = record[key]
            if path in seen_files and seen_files[path] != record["split"]:
                raise ValueError(f"File {path} referenced by splits {seen_files[path]} and {record['split']}")
            seen_files[path] = record["split"]
    leaked = {pid: sorted(s) for pid, s in splits_per_patient.items() if len(s) > 1}
    if leaked:
        raise ValueError(f"Patient-level leakage between splits: {leaked}")


def get_split_records(
    manifest: Mapping[str, Any],
    split: str,
    expected_size: int | None = None,
) -> list[dict[str, Any]]:
    """Return the ROI records of one split (manifest order preserved).

    ``split="all"`` returns every ROI of the manifest - for evaluation on a whole external
    dataset only (never for training)."""
    if split != "all" and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS} or 'all', got {split!r}")
    records = [dict(r) for r in manifest["rois"] if split == "all" or r["split"] == split]
    if expected_size is not None and len(records) != expected_size:
        raise ValueError(f"Split {split!r} has {len(records)} ROIs, expected {expected_size}")
    return records


def split_sizes(manifest: Mapping[str, Any]) -> dict[str, int]:
    counts = Counter(r["split"] for r in manifest["rois"])
    return {s: counts.get(s, 0) for s in SPLITS}


def resolve_roi_paths(record: Mapping[str, Any], root: str | Path = DEFAULT_ROOT) -> tuple[Path, Path]:
    """Resolve image/mask paths and make sure they are final files of the record's split."""
    root = Path(root).resolve()
    split_dir = (root / record["split"]).resolve()
    paths = []
    for key in ("image_npy", "mask_npy"):
        rel = str(record[key])
        lowered = rel.replace("\\", "/").lower()
        if any(part in lowered for part in FORBIDDEN_PATH_PARTS):
            raise ValueError(f"Refusing non-final/foreign file: {rel}")
        path = (root / rel).resolve()
        if path.parent != split_dir:
            raise ValueError(f"{rel} is not inside split directory {record['split']!r}")
        paths.append(path)
    return paths[0], paths[1]


def roi_id(record: Mapping[str, Any]) -> str:
    return f"{record['patient_id']}_{record['side']}"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_volume_zyx(path: str | Path) -> np.ndarray:
    """Memory-map a ``(X, Y, Z)`` ``.npy`` file and return a lazy ``(Z, Y, X)`` view."""
    array = np.load(path, mmap_mode="r")
    if array.ndim != 3:
        raise ValueError(f"{path}: expected 3D array, got shape {array.shape}")
    return array.transpose(2, 1, 0)


def load_roi_zyx(
    record: Mapping[str, Any], root: str | Path = DEFAULT_ROOT
) -> tuple[np.ndarray, np.ndarray]:
    """Return lazy ``(Z, Y, X)`` views of the raw CT (HU) and raw label mask."""
    image_path, mask_path = resolve_roi_paths(record, root)
    image = load_volume_zyx(image_path)
    mask = load_volume_zyx(mask_path)
    if image.shape != mask.shape:
        raise ValueError(f"{roi_id(record)}: image {image.shape} != mask {mask.shape}")
    expected = tuple(record.get("roi_shape", image.shape[::-1]))[::-1]
    if tuple(image.shape) != tuple(expected):
        raise ValueError(f"{roi_id(record)}: shape {image.shape} != manifest {expected} (ZYX)")
    return image, mask


def binarize_stone_mask(mask: np.ndarray) -> np.ndarray:
    """``0`` = background/kidney, ``1`` = stone (int64, ready for CE/Dice losses)."""
    return (np.asarray(mask) == STONE_LABEL).astype(np.int64)


# --------------------------------------------------------------------------- #
# Padding
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PadInfo:
    """Symmetric padding applied to the last three (Z, Y, X) axes."""

    original_shape: tuple[int, int, int]
    pad_width: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]

    @property
    def padded_shape(self) -> tuple[int, int, int]:
        return tuple(s + b + a for s, (b, a) in zip(self.original_shape, self.pad_width))  # type: ignore[return-value]

    @property
    def is_padded(self) -> bool:
        return any(b or a for b, a in self.pad_width)

    def slices(self) -> tuple[slice, slice, slice]:
        return tuple(slice(b, b + s) for s, (b, _) in zip(self.original_shape, self.pad_width))  # type: ignore[return-value]

    def crop(self, array: Any) -> Any:
        """Remove padding from the last 3 axes (works for NumPy arrays and torch tensors,
        e.g. ``(Z,Y,X)``, ``(C,Z,Y,X)`` or ``(B,C,Z,Y,X)``)."""
        if tuple(array.shape[-3:]) != self.padded_shape:
            raise ValueError(f"Array spatial shape {tuple(array.shape[-3:])} != padded {self.padded_shape}")
        return array[(Ellipsis, *self.slices())]

    def to_dict(self) -> dict[str, Any]:
        return {"original_shape": list(self.original_shape), "pad_width": [list(p) for p in self.pad_width]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PadInfo":
        return cls(
            original_shape=tuple(int(v) for v in data["original_shape"]),  # type: ignore[arg-type]
            pad_width=tuple((int(b), int(a)) for b, a in data["pad_width"]),  # type: ignore[arg-type]
        )


def compute_symmetric_pad(
    shape: Sequence[int], min_shape: Sequence[int] | None
) -> PadInfo:
    """Pad each axis up to ``min_shape`` (never crops); extra voxel goes to the end."""
    shape = tuple(int(s) for s in shape)
    if len(shape) != 3:
        raise ValueError(f"Expected 3D shape, got {shape}")
    if min_shape is None:
        widths = ((0, 0),) * 3
    else:
        if len(min_shape) != 3:
            raise ValueError(f"min_shape must have 3 entries (Z, Y, X), got {min_shape}")
        widths = []
        for size, target in zip(shape, min_shape):
            total = max(int(target) - size, 0)
            widths.append((total // 2, total - total // 2))
        widths = tuple(widths)
    return PadInfo(original_shape=shape, pad_width=widths)  # type: ignore[arg-type]


def pad_symmetric(
    image_hu: np.ndarray,
    mask: np.ndarray | None,
    min_shape: Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray | None, PadInfo]:
    """Pad CT with -1024 HU and mask with 0. Call BEFORE HU clipping/normalisation."""
    pad_info = compute_symmetric_pad(image_hu.shape, min_shape)
    if not pad_info.is_padded:
        return np.asarray(image_hu, dtype=np.float32), (None if mask is None else np.asarray(mask)), pad_info
    image = np.pad(
        np.asarray(image_hu, dtype=np.float32), pad_info.pad_width, mode="constant", constant_values=PAD_VALUE_HU
    )
    padded_mask = None
    if mask is not None:
        padded_mask = np.pad(np.asarray(mask), pad_info.pad_width, mode="constant", constant_values=PAD_VALUE_MASK)
    return image, padded_mask, pad_info


# --------------------------------------------------------------------------- #
# Intensity window and normalisation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NormStats:
    mean: float
    std: float


def clip_hu(image_hu: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(image_hu, dtype=np.float32), HU_MIN, HU_MAX)


def normalize(
    image_hu: np.ndarray,
    norm_mode: NormMode = "minmax",
    stats: NormStats | None = None,
) -> np.ndarray:
    """Clip to [-200, 1000] HU and normalise; returns float32."""
    clipped = clip_hu(image_hu)
    if norm_mode == "minmax":
        return ((clipped - HU_MIN) / HU_RANGE).astype(np.float32, copy=False)
    if norm_mode == "zscore_global":
        if stats is None:
            raise ValueError("norm_mode='zscore_global' requires train-split NormStats")
        return ((clipped - stats.mean) / stats.std).astype(np.float32, copy=False)
    raise ValueError(f"norm_mode must be one of {NORM_MODES}, got {norm_mode!r}")


def _train_fingerprint(train_records: Sequence[Mapping[str, Any]]) -> str:
    payload = "\n".join(sorted(f"{r['image_npy']}|{r['roi_shape']}" for r in train_records))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_global_stats(
    manifest: Mapping[str, Any],
    root: str | Path = DEFAULT_ROOT,
) -> NormStats:
    """Mean/std of clipped HU over ALL voxels of all ``train`` ROIs (no padding).

    Only the train split is ever read here, so val/test cannot leak into normalisation.
    """
    train_records = get_split_records(manifest, "train")
    if not train_records:
        raise ValueError("Train split is empty - cannot compute normalisation statistics")
    total = 0
    acc_sum = 0.0
    acc_sumsq = 0.0
    for record in train_records:
        image_path, _ = resolve_roi_paths(record, root)
        clipped = clip_hu(np.load(image_path, mmap_mode="r")).astype(np.float64)
        total += clipped.size
        acc_sum += float(clipped.sum())
        acc_sumsq += float(np.square(clipped).sum())
    mean = acc_sum / total
    var = max(acc_sumsq / total - mean * mean, 0.0)
    std = float(np.sqrt(var))
    if std <= 0.0:
        raise ValueError("Degenerate train statistics (std == 0)")
    return NormStats(mean=float(mean), std=std)


def load_or_compute_global_stats(
    manifest: Mapping[str, Any],
    root: str | Path = DEFAULT_ROOT,
    cache_path: str | Path = DEFAULT_STATS_CACHE,
    recompute: bool = False,
) -> NormStats:
    """Return cached train statistics; recompute if cache is missing/stale or ``recompute``."""
    cache_path = Path(cache_path)
    train_records = get_split_records(manifest, "train")
    fingerprint = _train_fingerprint(train_records)

    if cache_path.exists() and not recompute:
        with cache_path.open("r", encoding="utf-8") as handle:
            cached = json.load(handle)
        if (
            cached.get("split") == "train"
            and cached.get("train_fingerprint") == fingerprint
            and cached.get("hu_window") == [HU_MIN, HU_MAX]
        ):
            return NormStats(mean=float(cached["mean"]), std=float(cached["std"]))

    stats = compute_global_stats(manifest, root)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "norm_mode": "zscore_global",
                "split": "train",
                "hu_window": [HU_MIN, HU_MAX],
                "n_rois": len(train_records),
                "train_fingerprint": fingerprint,
                "mean": stats.mean,
                "std": stats.std,
            },
            handle,
            indent=2,
        )
    return stats


# --------------------------------------------------------------------------- #
# Full per-ROI pipeline
# --------------------------------------------------------------------------- #
@dataclass
class PreprocessedROI:
    image: np.ndarray  # float32, (Z, Y, X), normalised
    mask: np.ndarray  # int64, (Z, Y, X), {0, 1}
    pad_info: PadInfo
    record: dict[str, Any]

    @property
    def roi_id(self) -> str:
        return roi_id(self.record)


def preprocess_roi(
    record: Mapping[str, Any],
    root: str | Path = DEFAULT_ROOT,
    norm_mode: NormMode = "minmax",
    stats: NormStats | None = None,
    min_shape: Sequence[int] | None = None,
) -> PreprocessedROI:
    """load (mmap) -> (Z,Y,X) -> binary mask -> pad (-1024 HU / 0) -> clip -> normalise."""
    if norm_mode not in NORM_MODES:
        raise ValueError(f"norm_mode must be one of {NORM_MODES}, got {norm_mode!r}")
    if norm_mode == "zscore_global" and stats is None:
        raise ValueError("norm_mode='zscore_global' requires stats from load_or_compute_global_stats()")

    image_hu, raw_mask = load_roi_zyx(record, root)
    mask = binarize_stone_mask(raw_mask)
    image_hu, mask, pad_info = pad_symmetric(image_hu, mask, min_shape)
    image = normalize(image_hu, norm_mode, stats)
    return PreprocessedROI(
        image=np.ascontiguousarray(image, dtype=np.float32),
        mask=np.ascontiguousarray(mask, dtype=np.int64),
        pad_info=pad_info,
        record=dict(record),
    )
