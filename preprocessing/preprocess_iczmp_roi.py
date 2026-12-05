"""Resample ICZMP CT volumes and extract kidney ROIs exactly like the Chinese set.

Step 3 of ``datasets/iczmp/PLAN.md``. Uses the functions and constants of
``preprocess_chinese_roi.py`` (spacing ``(0.75, 0.75, 1.25)`` mm, linear CT
resampling with -1024 padding, margin ``(27, 27, 16)`` voxels, kidneys over
15 ml, kidney mask resampled by index-space SDT as in ``preprocessed_roi_sdt``).

Differences forced by the data:

* kidney masks come from TotalSegmentator (``totalseg/PacN``), so the side is
  taken from its labels (kidney_right / kidney_left) instead of component order;
* there are no stone masks yet: ROI masks hold only the kidney (label 2) and
  ``has_stone`` is false until masks are drawn in ``scripts/mask_editor.py``;
* manual kidney extents from ``roi_overrides.json`` replace TotalSegmentator
  for that side;
* every ROI lists the annotated stone slices (``stones_slices`` and notes from
  info.txt) converted to ROI-local z indices, to know where to draw.

    python preprocessing\\preprocess_iczmp_roi.py
    python preprocessing\\preprocess_iczmp_roi.py --update --patient Pac10

``--update`` recomputes only the given patients inside an existing output
(e.g. after drawing a manual ROI) and merges them into its manifest and
report. It refuses to touch a patient whose masks already contain drawn stones
or have a mask_editor backup.
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.preprocess_chinese_roi import (  # noqa: E402
    MARGIN_VOXELS,
    MIN_COMPONENT_VOLUME_MM3,
    TARGET_SPACING,
    crop_affine,
    resample_pair,
)

DEFAULT_SOURCE = ROOT / "datasets" / "iczmp"
SPLIT = "test"
LABEL_KIDNEY = 2
# TotalSegmentator multilabel ("total" task) -> ROI side, as in the Chinese set.
SIDES = {"R": ("kidney_right", 2), "L": ("kidney_left", 3)}
# Patients left out of this step for now, with the reason.
DEFERRED_PATIENTS = {
    "Pac12": "Kidney ROI not found: extreme scoliosis, TotalSegmentator misses both "
             "kidneys (also after +-90 deg rotation); decision postponed",
}


def stone_bands(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Annotated stone ranges of a patient (RAS z of the preprocessed_ras image)."""
    bands = [{"z": [a, b], "source": "stones_slices"} for a, b in record.get("stone_slices_z", [])]
    for note in record.get("slice_notes", []):
        bands.append({"z": list(note["z_range"]), "source": "info_note_" + note["status"]})
    return sorted(bands, key=lambda b: b["z"])


def source_z_to_target(z: float, source_affine: np.ndarray, target_affine: np.ndarray) -> float:
    """z index of the source grid -> z index of the resampled grid (axial RAS grids)."""
    world = source_affine @ np.array([0.0, 0.0, z, 1.0])
    return float((np.linalg.inv(target_affine) @ world)[2])


def bands_in_roi(bands, start_z: int, depth: int, source_affine, target_affine) -> list[dict[str, Any]]:
    """Stone ranges overlapping an ROI, as ROI-local z indices (clipped)."""
    result = []
    for band in bands:
        low = source_z_to_target(band["z"][0] - 0.5, source_affine, target_affine) - start_z
        high = source_z_to_target(band["z"][1] + 0.5, source_affine, target_affine) - start_z
        low_i, high_i = int(np.floor(low)), int(np.ceil(high))
        if high_i < 0 or low_i > depth - 1:
            continue
        result.append({
            "z_roi": [max(low_i, 0), min(high_i, depth - 1)],
            "z_source": band["z"],
            "source": band["source"],
        })
    return result


def largest_component(binary: np.ndarray) -> np.ndarray:
    labeled, count = ndimage.label(binary, structure=ndimage.generate_binary_structure(3, 1))
    if not count:
        return np.zeros_like(binary)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == int(np.argmax(sizes))


def extent_to_target(low, high, source_affine, target_affine, target_shape) -> tuple[np.ndarray, np.ndarray]:
    """Manual kidney extent (source voxel indices, inclusive) -> target voxel box."""
    corners = np.array([[x, y, z, 1.0] for x in (low[0], high[0]) for y in (low[1], high[1])
                        for z in (low[2], high[2])])
    target = (np.linalg.inv(target_affine) @ source_affine @ corners.T).T[:, :3]
    t_low = np.clip(np.floor(target.min(axis=0)), 0, np.array(target_shape) - 1).astype(int)
    t_high = np.clip(np.ceil(target.max(axis=0)), 0, np.array(target_shape) - 1).astype(int)
    return t_low, t_high


def crop_box(minimum: np.ndarray, maximum_inclusive: np.ndarray, shape) -> tuple[np.ndarray, np.ndarray]:
    """Same arithmetic as preprocess_chinese_roi.roi_records."""
    start = np.maximum(minimum - np.asarray(MARGIN_VOXELS), 0)
    stop = np.minimum(maximum_inclusive + 1 + np.asarray(MARGIN_VOXELS), shape)
    return start.astype(int), stop.astype(int)


def process_patient(task: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    source, output = Path(task["source"]), Path(task["output"])
    record, overrides = task["record"], task["overrides"]
    pid = record["patient_id"]

    image = nib.load(str(source / "preprocessed_ras" / Path(record["image"].replace("\\", "/"))))
    seg = nib.load(str(source / "totalseg" / pid / f"{pid}_totalseg.nii.gz"))
    if nib.aff2axcodes(image.affine) != ("R", "A", "S"):
        raise ValueError(f"{pid}: image is not RAS")
    if image.shape != seg.shape or not np.allclose(image.affine, seg.affine, atol=1e-4):
        raise ValueError(f"{pid}: TotalSegmentator mask geometry differs from image")

    labels = np.asarray(seg.dataobj, dtype=np.uint8)
    manual_sides = {side for side, (name, _) in SIDES.items() if name in overrides}
    side_labels = {side: label for side, (_, label) in SIDES.items() if side not in manual_sides}
    kidney = np.isin(labels, list(side_labels.values()))
    kidney_nifti = nib.Nifti1Image(np.where(kidney, LABEL_KIDNEY, 0).astype(np.uint8), image.affine)
    side_nifti = nib.Nifti1Image(np.where(kidney, labels, 0).astype(np.uint8), image.affine)

    res_image, res_mask, target_affine, _ = resample_pair(image, kidney_nifti, "sdt", sdt_sampling=False)
    target = nib.Nifti1Image(res_image, target_affine)
    res_sides = np.asarray(resample_from_to(side_nifti, target, order=0, cval=0).dataobj, dtype=np.uint8)
    voxel_ml = float(np.prod(TARGET_SPACING)) / 1000.0
    min_ml = MIN_COMPONENT_VOLUME_MM3 / 1000.0

    bands = stone_bands(record)
    entries, warnings, kidney_ml = [], [], {}
    for side, (name, label) in SIDES.items():
        if side in manual_sides:
            entry = overrides[name]
            if list(entry["shape"]) != list(image.shape):
                raise ValueError(f"{pid}/{name}: manual ROI drawn on a different volume shape")
            low, high = extent_to_target(entry["kidney_low"], entry["kidney_high"], image.affine,
                                         target_affine, res_image.shape)
            kidney_source = "manual"
        else:
            component = largest_component(res_sides == label)
            kidney_ml[name] = round(float(component.sum()) * voxel_ml, 1)
            if kidney_ml[name] <= min_ml:
                warnings.append(f"{name.upper()}_BELOW_{min_ml:g}ML ({kidney_ml[name]} ml): no ROI, "
                                "draw a manual ROI in tools/view_totalseg.py")
                continue
            coordinates = np.argwhere(component)
            low, high = coordinates.min(axis=0), coordinates.max(axis=0)
            kidney_source = "totalsegmentator"
        start, stop = crop_box(low, high, res_image.shape)
        region = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
        roi_image, roi_mask = res_image[region], res_mask[region]

        image_npy = output / SPLIT / f"{pid}_{side}_img.npy"
        mask_npy = output / SPLIT / f"{pid}_{side}_mask.npy"
        np.save(image_npy, roi_image, allow_pickle=False)
        np.save(mask_npy, roi_mask, allow_pickle=False)
        affine = crop_affine(target_affine, start)
        nib.save(nib.Nifti1Image(roi_image, affine), str(output / "debug_nifti" / f"{pid}_{side}_img.nii.gz"))
        nib.save(nib.Nifti1Image(roi_mask, affine), str(output / "debug_nifti" / f"{pid}_{side}_mask.nii.gz"))

        roi_bands = bands_in_roi(bands, int(start[2]), roi_image.shape[2], image.affine, target_affine)
        roi_entry = {
            "split": SPLIT,
            "patient_id": pid,
            "side": side,
            "image_npy": str(image_npy.relative_to(output)),
            "mask_npy": str(mask_npy.relative_to(output)),
            "roi_shape": list(roi_image.shape),
            "has_stone": False,
            "stone_voxels_in_roi": 0,
            "roi_type": "kidney",
            "kidney_source": kidney_source,
            "roi_start_resampled": start.tolist(),
            "annotated_stone_z": roi_bands,
        }
        if record.get("hard_example"):
            roi_entry["hard_example"] = record["hard_example"]
        entries.append(roi_entry)

    # stone ranges not covered by any ROI of this patient (ureter / bladder)
    outside = []
    for band in bands:
        covered = any(any(b["z_source"] == band["z"] for b in e["annotated_stone_z"]) for e in entries)
        if not covered:
            outside.append(band)
    return {
        "patient_id": pid,
        "roi_count": len(entries),
        "sides": "".join(e["side"] for e in entries),
        "kidney_ml": kidney_ml,
        "manual_sides": sorted(manual_sides),
        "annotated_ranges": len(bands),
        "annotated_outside_rois": outside,
        "warnings": warnings,
        "hard_example": record.get("hard_example", ""),
        "roi_entries": entries,
        "seconds": round(time.perf_counter() - started, 1),
    }


REPORT_COLUMNS = ("split", "patient_id", "roi_count", "sides", "kidney_right_ml", "kidney_left_ml",
                  "manual_sides", "annotated_ranges", "annotated_outside_rois", "hard_example", "warnings",
                  "processing_time_sec")
EDITOR_BACKUP_DIRNAME = "masks_backup_sdt"


def patient_number(patient_id: str) -> int:
    return int(patient_id[3:]) if patient_id[3:].isdigit() else 10**6


def report_row(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "split": SPLIT,
        "patient_id": r["patient_id"],
        "roi_count": r["roi_count"],
        "sides": r["sides"],
        "kidney_right_ml": r["kidney_ml"].get("kidney_right", ""),
        "kidney_left_ml": r["kidney_ml"].get("kidney_left", ""),
        "manual_sides": ";".join(r["manual_sides"]),
        "annotated_ranges": r["annotated_ranges"],
        "annotated_outside_rois": ";".join(f"{b['z'][0]}-{b['z'][1]}({b['source']})"
                                           for b in r["annotated_outside_rois"]),
        "hard_example": r["hard_example"],
        "warnings": ";".join(r["warnings"]),
        "processing_time_sec": r["seconds"],
    }


def check_safe_to_replace(output: Path, manifest: dict[str, Any], patients: set[str]) -> None:
    """Refuse to overwrite ROIs whose masks were already edited."""
    for entry in manifest["rois"]:
        if entry["patient_id"] not in patients:
            continue
        mask_path = output / Path(entry["mask_npy"].replace("\\", "/"))
        backup = output / EDITOR_BACKUP_DIRNAME / entry["split"] / mask_path.name
        if backup.exists() or (mask_path.is_file() and (np.load(mask_path) == 1).any()):
            raise ValueError(f"{entry['patient_id']}_{entry['side']}: mask already edited (stones drawn or "
                             "editor backup exists); not overwriting")


def remove_patient_files(output: Path, patient_id: str) -> None:
    for path in list((output / SPLIT).glob(f"{patient_id}_*.npy")) + \
            list((output / "debug_nifti").glob(f"{patient_id}_*.nii.gz")):
        path.unlink()


def write_outputs(output: Path, results: list[dict[str, Any]], skipped: list[dict[str, str]],
                  source: Path, previous: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write manifest and report; ``previous`` keeps the other patients when updating."""
    updated = {r["patient_id"] for r in results} | {s["patient_id"] for s in skipped}
    rows = [report_row(r) for r in results]
    rois = [entry for result in results for entry in result["roi_entries"]]
    warnings = {r["patient_id"]: r["warnings"] for r in results if r["warnings"]}
    outside = {r["patient_id"]: r["annotated_outside_rois"] for r in results if r["annotated_outside_rois"]}
    if previous:
        rows += [row for row in previous["rows"] if row["patient_id"] not in updated]
        rois += [e for e in previous["manifest"]["rois"] if e["patient_id"] not in updated]
        warnings.update({k: v for k, v in previous["manifest"]["warnings"].items() if k not in updated})
        outside.update({k: v for k, v in previous["manifest"]["annotated_stones_outside_rois"].items()
                        if k not in updated})
        skipped = skipped + [s for s in previous["manifest"]["skipped_patients"] if s["patient_id"] not in updated]
    rows.sort(key=lambda row: patient_number(row["patient_id"]))
    rois.sort(key=lambda e: (patient_number(e["patient_id"]), e["side"]))
    skipped = sorted(skipped, key=lambda s: patient_number(s["patient_id"]))
    warnings = dict(sorted(warnings.items(), key=lambda kv: patient_number(kv[0])))
    outside = dict(sorted(outside.items(), key=lambda kv: patient_number(kv[0])))
    manifest = {
        "source_patients": str((source / "patients.json").resolve()),
        "source_ras_manifest": str((source / "preprocessed_ras" / "manifest.json").resolve()),
        "kidney_masks": "TotalSegmentator task 'total' (totalseg/PacN), labels 2/3 -> 2",
        "target_spacing_mm": list(TARGET_SPACING),
        "margin_voxels": list(MARGIN_VOXELS),
        "minimum_component_volume_mm3": MIN_COMPONENT_VOLUME_MM3,
        "mask_resampling_mode": "sdt",
        "sdt_distance_space": "index",
        "array_axes": "X, Y, Z of the resampled RAS volume (as in the Chinese set)",
        "stone_masks": "none yet - draw with scripts/mask_editor.py",
        "annotated_stone_z_note": "annotated_stone_z: stone slice ranges from patients.json mapped to ROI-local z; z only - a range is listed for both kidneys when it overlaps both, the side is not known from slices",
        "roi_count": len(rois),
        "skipped_patients": skipped,
        "warnings": warnings,
        "annotated_stones_outside_rois": outside,
        "rois": rois,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    with (output / "preprocessing_report.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def preprocess(source: Path, output: Path, workers: int, patients: tuple[str, ...] = (),
               update: bool = False) -> dict[str, Any]:
    previous = None
    if update:
        if not patients:
            raise ValueError("--update needs at least one --patient")
        if not (output / "manifest.json").is_file():
            raise ValueError(f"--update needs an existing output with manifest.json: {output}")
        with (output / "preprocessing_report.csv").open(encoding="utf-8", newline="") as handle:
            previous = {"manifest": json.loads((output / "manifest.json").read_text(encoding="utf-8")),
                        "rows": list(csv.DictReader(handle))}
        check_safe_to_replace(output, previous["manifest"], set(patients))
    elif output.exists():
        raise ValueError(f"Output directory already exists: {output} (use --update --patient ...)")
    records = json.loads((source / "patients.json").read_text(encoding="utf-8"))["splits"][SPLIT]
    known = {r["patient_id"] for r in records}
    unknown = set(patients) - known
    if unknown:
        raise ValueError(f"Not in patients.json: {', '.join(sorted(unknown))}")
    overrides_path = source / "roi_overrides.json"
    overrides = json.loads(overrides_path.read_text(encoding="utf-8")) if overrides_path.is_file() else {}

    skipped, tasks = [], []
    for record in records:
        pid = record["patient_id"]
        if patients and pid not in patients:
            continue
        if pid in DEFERRED_PATIENTS:
            skipped.append({"patient_id": pid, "reason": DEFERRED_PATIENTS[pid]})
            continue
        tasks.append({"source": str(source), "output": str(output), "record": record,
                      "overrides": overrides.get(pid, {})})

    if update:
        for pid in patients:
            remove_patient_files(output, pid)
    else:
        output.mkdir(parents=True)
        (output / SPLIT).mkdir()
        (output / "debug_nifti").mkdir()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for result in executor.map(process_patient, tasks):
            print(f"{result['patient_id']}: ROIs {result['sides'] or '-'}  {result['seconds']} s"
                  + (f"  WARNING {'; '.join(result['warnings'])}" if result["warnings"] else ""), flush=True)
            results.append(result)
    return write_outputs(output, results, skipped, source, previous)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_SOURCE / "preprocessed_roi")
    parser.add_argument("--workers", type=int, default=3, help="Parallel patients (SDT needs a few GB each)")
    parser.add_argument("--patient", action="append", default=[], help="Only this patient; repeatable")
    parser.add_argument("--update", action="store_true",
                        help="Recompute --patient inside the existing output and merge the manifest")
    args = parser.parse_args()
    try:
        manifest = preprocess(args.source, args.output, args.workers, tuple(args.patient), args.update)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(f"\nROIs: {manifest['roi_count']}  skipped: {[s['patient_id'] for s in manifest['skipped_patients']]}")
    for pid, warnings in manifest["warnings"].items():
        print(f"  {pid}: {'; '.join(warnings)}")
    print("Annotated stones outside kidney ROIs (ureter/bladder, step 4):")
    for pid, bands in manifest["annotated_stones_outside_rois"].items():
        print(f"  {pid}: " + ", ".join(f"z {b['z'][0]}-{b['z'][1]} ({b['source']})" for b in bands))
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
