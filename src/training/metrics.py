"""3D evaluation metrics on full ROIs (spacing 0.75 x 0.75 x 1.25 mm -> 0.703125 mm^3 per voxel).

Evaluation is ALWAYS done in 3D on the whole ROI (padding removed), for both models,
so the 3D and 2.5D models are compared with the same measure.

* Voxel metrics: Dice, IoU (Jaccard), Precision, Recall (Art. 2 Sec. II-D Eq. 1-4,
  Art. 3 Sec. 4 - references as given in the specification). Reported as
  - ``global``: TP/FP/FN summed over all ROIs of the split (one big volume),
  - ``positive_mean``: mean over ROIs that contain a stone (per-ROI Dice is undefined
    (0/0) for a healthy kidney, so healthy ROIs are judged by object-level FP instead).
* Size strata (Art. 3 Sec. 3.1.4 / Table 3): volume of the largest 26-connected GT
  component in the ROI: ``small <= 28 mm^3``, ``medium 28-315 mm^3``, ``large > 315 mm^3``.
  Dice is stratified per ROI (largest component); object detection per GT object (its own size).
* Object metrics (``scipy.ndimage.label``, **26-connectivity**; Art. 2 Sec. III-F, Art. 4
  Sec. 4 Fig. 4-5): a GT stone is detected if >= 1 predicted voxel overlaps it; a
  predicted component is a false positive if it overlaps no GT voxel.
  26-connectivity (voxels touching by a face, edge or corner form one object) - decision N1
  2026-12-16: the articles do not specify it; 6-connectivity split stones into diagonal
  fragments (Chinese +5.4% objects, Barlicki +4.3%, fragments median 8 voxels) that counted as
  separate, easily "missed" stones; the Barlicki export, mask editor and viewers use 26 too.
  The Chinese split (tools/split_chinese.py) stays 6-connected (size class differs for 1 ROI).
* ``bootstrap_ci``: percentile bootstrap, 95% CI, resampling **patients** (cluster bootstrap): both
  kidneys of a patient are drawn together, because they share scanner, protocol and disease and are
  not independent (Art. 7: "whole patients, not individual images, were resampled"; decision P4).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import ndimage

from src.data.preprocessing import SPACING_ZYX_MM

VOXEL_VOLUME_MM3 = float(np.prod(SPACING_ZYX_MM))  # 0.703125
SIZE_CATEGORIES = ("small", "medium", "large")
SMALL_MAX_MM3 = 28.0
LARGE_MIN_MM3 = 315.0
CONNECTIVITY_26 = ndimage.generate_binary_structure(3, 3)  # 3x3x3 neighbourhood
VOXEL_METRICS = ("dice", "iou", "precision", "recall")


def size_category(volume_mm3: float) -> str:
    """Art. 3 Table 3 size class of a stone volume (mm^3)."""
    if volume_mm3 <= SMALL_MAX_MM3:
        return "small"
    if volume_mm3 <= LARGE_MIN_MM3:
        return "medium"
    return "large"


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else math.nan


def compute_roi_metrics(
    pred: np.ndarray, gt: np.ndarray, voxel_volume_mm3: float = VOXEL_VOLUME_MM3
) -> dict[str, Any]:
    """Voxel + object metrics of one ROI. ``pred``, ``gt``: binary ``(Z, Y, X)`` arrays.

    Conventions: healthy ROI (empty GT) -> dice/iou/recall = NaN (undefined);
    positive ROI with an empty prediction -> precision = 0 (a missed stone is penalised).
    """
    pred = np.asarray(pred).astype(bool)
    gt = np.asarray(gt).astype(bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    tp = int(np.count_nonzero(pred & gt))
    n_pred = int(np.count_nonzero(pred))
    n_gt = int(np.count_nonzero(gt))
    fp, fn = n_pred - tp, n_gt - tp
    has_stone = n_gt > 0

    row: dict[str, Any] = {
        "has_stone": has_stone,
        "gt_voxels": n_gt,
        "pred_voxels": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_volume_mm3": n_gt * voxel_volume_mm3,
        "pred_volume_mm3": n_pred * voxel_volume_mm3,
        "dice": _ratio(2 * tp, 2 * tp + fp + fn) if has_stone else math.nan,
        "iou": _ratio(tp, tp + fp + fn) if has_stone else math.nan,
        "precision": _ratio(tp, n_pred) if n_pred else (0.0 if has_stone else math.nan),
        "recall": _ratio(tp, n_gt) if has_stone else math.nan,
    }

    gt_lab, n_gt_obj = ndimage.label(gt, structure=CONNECTIVITY_26)
    pred_lab, n_pred_obj = ndimage.label(pred, structure=CONNECTIVITY_26)
    detected = set(np.unique(gt_lab[pred & (gt_lab > 0)]).tolist())
    tp_pred = set(np.unique(pred_lab[gt & (pred_lab > 0)]).tolist())
    gt_sizes_mm3 = np.bincount(gt_lab.ravel(), minlength=n_gt_obj + 1)[1:] * voxel_volume_mm3
    largest = float(gt_sizes_mm3.max()) if n_gt_obj else 0.0
    row.update(
        {
            "largest_component_mm3": largest,
            "size_category": size_category(largest) if has_stone else "none",
            "n_gt_objects": int(n_gt_obj),
            "n_detected_objects": len(detected),
            "n_pred_objects": int(n_pred_obj),
            "n_tp_pred_objects": len(tp_pred),
            "n_fp_objects": int(n_pred_obj) - len(tp_pred),
        }
    )
    for cat in SIZE_CATEGORIES:
        ids = [i + 1 for i, v in enumerate(gt_sizes_mm3) if size_category(float(v)) == cat]
        row[f"gt_objects_{cat}"] = len(ids)
        row[f"detected_objects_{cat}"] = sum(i in detected for i in ids)
    return row


def bootstrap_ci(
    per_roi_values: Sequence[float] | np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
    statistic: Callable[[np.ndarray], float] | None = None,
    groups: Sequence[Any] | None = None,
) -> dict[str, float]:
    """Percentile bootstrap CI (Art. 7 Sec. 2.10).

    1D input: NaNs are dropped, statistic = mean. 2D input ``(n_rois, k)``: rows are
    resampled together and ``statistic`` (required) maps the resampled array to a float
    (used e.g. for global Dice from per-ROI TP/FP/FN).

    ``groups`` (e.g. patient ids, one per ROI): **cluster bootstrap** - each resample draws
    ``n_groups`` groups with replacement and takes ALL ROIs of every drawn group, so the kidneys of
    one patient are never split. ``None``: every ROI is its own group (plain bootstrap over ROIs).
    The point estimate (``mean``) is the same in both cases; only the interval changes.
    """
    values = np.asarray(per_roi_values, dtype=np.float64)
    group_ids = None if groups is None else np.asarray([str(g) for g in groups], dtype=object)
    if group_ids is not None and len(group_ids) != len(values):
        raise ValueError(f"{len(group_ids)} group ids for {len(values)} values")
    if values.ndim == 1:
        keep = ~np.isnan(values)
        values = values[keep]
        if group_ids is not None:
            group_ids = group_ids[keep]
        statistic = statistic or (lambda a: float(np.mean(a)))
    elif statistic is None:
        raise ValueError("statistic is required for 2D input")
    n = len(values)
    if n == 0:
        return {"mean": math.nan, "ci_low": math.nan, "ci_high": math.nan, "n": 0, "n_groups": 0}
    if group_ids is None:
        members = [np.array([i]) for i in range(n)]
    else:
        _, inverse = np.unique(group_ids, return_inverse=True)
        members = [np.nonzero(inverse == g)[0] for g in range(int(inverse.max()) + 1)]
    n_groups = len(members)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_resamples):
        drawn = rng.integers(0, n_groups, size=n_groups)
        stats.append(statistic(values[np.concatenate([members[k] for k in drawn])]))
    stats = np.array(stats)
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": float(statistic(values)),
        "ci_low": float(np.nanquantile(stats, alpha)),
        "ci_high": float(np.nanquantile(stats, 1.0 - alpha)),
        "n": int(n),
        "n_groups": int(n_groups),
    }


def _f1(recall: float, precision: float) -> float:
    """Object-level F1 = harmonic mean of object recall and object precision (0 if both are 0)."""
    if math.isnan(recall) or math.isnan(precision):
        return math.nan
    return 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)


def _global_from_counts(counts: np.ndarray) -> dict[str, float]:
    tp, fp, fn = counts[:, 0].sum(), counts[:, 1].sum(), counts[:, 2].sum()
    return {
        "dice": _ratio(2 * tp, 2 * tp + fp + fn),
        "iou": _ratio(tp, tp + fp + fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
    }


def _plain(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    return {"mean": float(arr.mean()) if len(arr) else math.nan, "n": int(len(arr))}


def aggregate_metrics(
    rows: Sequence[Mapping[str, Any]], ci: bool = True, n_resamples: int = 2000, seed: int = 42
) -> dict[str, Any]:
    """Split-level summary from ``compute_roi_metrics`` rows (optionally with 95% bootstrap CIs)."""
    if not rows:
        raise ValueError("No ROIs to aggregate")
    positives = [r for r in rows if r["has_stone"]]
    healthy = [r for r in rows if not r["has_stone"]]
    # cluster bootstrap over patients (P4) when every row carries a patient id
    by_patient = all(r.get("patient_id") is not None for r in rows)

    def gid(subset: Sequence[Mapping[str, Any]]) -> list[Any] | None:
        return [r["patient_id"] for r in subset] if by_patient else None

    def summarise(values: Sequence[float], groups: list[Any] | None) -> dict[str, float]:
        return bootstrap_ci(values, n_resamples, seed, groups=groups) if ci else _plain(values)

    counts = np.array([[r["tp"], r["fp"], r["fn"]] for r in rows], dtype=np.float64)
    voxel_global: dict[str, Any] = {}
    for metric, value in _global_from_counts(counts).items():
        entry: dict[str, Any] = {"value": value}
        if ci:
            boot = bootstrap_ci(counts, n_resamples, seed, statistic=lambda a, m=metric: _global_from_counts(a)[m],
                                groups=gid(rows))
            entry.update(ci_low=boot["ci_low"], ci_high=boot["ci_high"])
        voxel_global[metric] = entry

    voxel_positive_mean = {m: summarise([r[m] for r in positives], gid(positives)) for m in VOXEL_METRICS}

    strata: dict[str, Any] = {}
    for cat in SIZE_CATEGORIES:
        cat_rows = [r for r in positives if r["size_category"] == cat]
        n_obj = sum(r[f"gt_objects_{cat}"] for r in rows)
        n_det = sum(r[f"detected_objects_{cat}"] for r in rows)
        strata[cat] = {
            "n_rois": len(cat_rows),
            "dice": summarise([r["dice"] for r in cat_rows], gid(cat_rows)),
            "n_gt_objects": int(n_obj),
            "n_detected_objects": int(n_det),
            "object_recall": _ratio(n_det, n_obj),
        }

    n_gt_obj = sum(r["n_gt_objects"] for r in rows)
    n_pred_obj = sum(r["n_pred_objects"] for r in rows)
    fp_healthy = sum(r["n_fp_objects"] for r in healthy)
    objects = {
        "n_gt_objects": int(n_gt_obj),
        "n_detected_objects": int(sum(r["n_detected_objects"] for r in rows)),
        "n_pred_objects": int(n_pred_obj),
        "object_recall": _ratio(sum(r["n_detected_objects"] for r in rows), n_gt_obj),
        "object_precision": _ratio(sum(r["n_tp_pred_objects"] for r in rows), n_pred_obj),
        "object_f1": _f1(_ratio(sum(r["n_detected_objects"] for r in rows), n_gt_obj),
                         _ratio(sum(r["n_tp_pred_objects"] for r in rows), n_pred_obj)),
        "fp_per_roi": _ratio(sum(r["n_fp_objects"] for r in rows), len(rows)),
        "fp_on_healthy_rois": int(fp_healthy),
        "fp_per_healthy_roi": _ratio(fp_healthy, len(healthy)),
        "healthy_roi_specificity": _ratio(sum(r["pred_voxels"] == 0 for r in healthy), len(healthy)),
    }
    return {
        "n_rois": len(rows),
        "n_patients": len({r["patient_id"] for r in rows}) if by_patient else None,
        "bootstrap_unit": ("patient" if by_patient else "roi") if ci else None,
        "n_positive_rois": len(positives),
        "n_healthy_rois": len(healthy),
        "voxel_volume_mm3": VOXEL_VOLUME_MM3,
        "size_thresholds_mm3": {"small_max": SMALL_MAX_MM3, "large_min": LARGE_MIN_MM3},
        "voxel_global": voxel_global,
        "voxel_positive_mean": voxel_positive_mean,
        "size_strata": strata,
        "objects": objects,
    }


def to_jsonable(obj: Any) -> Any:
    """Replace NaN/inf with None and NumPy scalars with Python types (strict JSON)."""
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
