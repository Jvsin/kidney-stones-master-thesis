"""Resample Chinese CT volumes and extract fixed-margin kidney ROIs."""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output
from scipy import ndimage
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.dataset_paths import portable_path  # noqa: E402

DEFAULT_MANIFEST = ROOT / "datasets" / "chinese" / "preprocessed_ras" / "manifest.json"
DEFAULT_OUTPUT = ROOT / "datasets" / "chinese" / "preprocessed_roi"
TARGET_SPACING = (0.75, 0.75, 1.25)
MARGIN_VOXELS = (27, 27, 16)
MIN_COMPONENT_VOLUME_MM3 = 15_000.0
SMALL_STONE_MAX_MM3 = 28.0  # same threshold as tools/split_chinese.py
DEBUG_PATIENT_IDS = {
    "wd0000_ps",
    "wd0002_ps",
    "wd0005_ps",
    "wd0023_ps",
    "wd0249_ps",
}
SPLITS = ("train", "val", "test")


def resample_pair(
    image: nib.spatialimages.SpatialImage,
    mask: nib.spatialimages.SpatialImage,
    mask_mode: str = "nearest",
    sdt_sampling: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if mask_mode not in {"nearest", "soft-classwise", "sdt"}:
        raise ValueError(f"Unknown mask resampling mode: {mask_mode}")
    if image.shape != mask.shape or not np.allclose(image.affine, mask.affine):
        raise ValueError(
            f"Image/mask geometry differs: {image.shape} vs {mask.shape}"
        )

    image_res = resample_to_output(
        image, TARGET_SPACING, order=1, cval=-1024
    )
    if mask_mode == "nearest":
        mask_res = resample_from_to(mask, image_res, order=0, cval=0)
        output_mask = np.asarray(mask_res.dataobj, dtype=np.uint8)
        sdt_fallback_components = 0
    elif mask_mode == "soft-classwise":
        source_mask = np.asanyarray(mask.dataobj)
        output_mask = np.zeros(image_res.shape, dtype=np.uint8)
        class_masks = {}
        for label in (1, 2):
            binary = nib.Nifti1Image(
                (source_mask == label).astype(np.float32), mask.affine
            )
            class_masks[label] = np.asarray(
                resample_from_to(binary, image_res, order=1, cval=0).dataobj
            ) >= 0.5
        output_mask[class_masks[2]] = 2
        output_mask[class_masks[1]] = 1
        sdt_fallback_components = 0
    else:
        source_mask = np.asanyarray(mask.dataobj)
        output_mask = np.zeros(image_res.shape, dtype=np.uint8)
        orig_spacing = (
            tuple(float(value) for value in mask.header.get_zooms()[:3])
            if sdt_sampling
            else None
        )
        for label in (2, 1):
            binary = source_mask == label
            if not np.any(binary):
                continue
            coordinates = np.argwhere(binary)
            start = np.maximum(coordinates.min(axis=0) - 10, 0)
            stop = np.minimum(coordinates.max(axis=0) + 11, binary.shape)
            region = tuple(slice(int(begin), int(end)) for begin, end in zip(start, stop))
            cropped_binary = binary[region]
            edt_in = ndimage.distance_transform_edt(
                cropped_binary, sampling=orig_spacing
            )
            edt_out = ndimage.distance_transform_edt(
                ~cropped_binary, sampling=orig_spacing
            )
            signed_distance = np.full(binary.shape, -100.0, dtype=np.float32)
            signed_distance[region] = edt_in - edt_out
            signed_distance_nifti = nib.Nifti1Image(signed_distance, mask.affine)
            signed_distance_res = np.asarray(
                resample_from_to(
                    signed_distance_nifti,
                    image_res,
                    order=1,
                    cval=-100.0,
                ).dataobj
            )
            output_mask[signed_distance_res > 0] = label

        sdt_fallback_components = 0
        if np.any(source_mask == 1):
            component_labels, component_count = ndimage.label(
                source_mask == 1,
                structure=ndimage.generate_binary_structure(3, 1),
            )
            if component_count:
                component_res = np.asarray(
                    resample_from_to(
                        nib.Nifti1Image(
                            component_labels.astype(np.int32), mask.affine
                        ),
                        image_res,
                        order=0,
                        cval=0,
                    ).dataobj
                )
                for component_id in range(1, component_count + 1):
                    fallback_region = component_res == component_id
                    if np.any(fallback_region) and not np.any(
                        (output_mask == 1) & fallback_region
                    ):
                        output_mask[fallback_region] = 1
                        sdt_fallback_components += 1

    resampled_image = np.asarray(image_res.dataobj)
    if output_mask.shape != resampled_image.shape:
        raise ValueError(
            f"Resampled image/mask shapes differ: "
            f"{resampled_image.shape} vs {output_mask.shape}"
        )

    image_min = float(resampled_image.min())
    image_max = float(resampled_image.max())
    if image_min < np.iinfo(np.int16).min or image_max > np.iinfo(np.int16).max:
        raise ValueError(
            f"Resampled HU values exceed int16 range: [{image_min}, {image_max}]"
        )
    output_image = np.rint(resampled_image).astype(np.int16)
    labels = np.unique(output_mask)
    if not set(labels.tolist()).issubset({0, 1, 2}):
        raise ValueError(f"Unexpected mask labels after resampling: {labels.tolist()}")

    if nib.aff2axcodes(image_res.affine) != ("R", "A", "S"):
        raise ValueError("Resampled output is not RAS")
    return (
        output_image,
        output_mask,
        np.asarray(image_res.affine),
        sdt_fallback_components,
    )


def stone_hu_statistics(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    values = np.asarray(image)[np.asarray(mask) == 1]
    if not len(values):
        return {
            "stone_mean_hu": float("nan"),
            "stone_max_hu": float("nan"),
            "stone_hu_gt_130_percent": float("nan"),
        }
    return {
        "stone_mean_hu": float(values.mean()),
        "stone_max_hu": float(values.max()),
        "stone_hu_gt_130_percent": float((values > 130).mean() * 100),
    }


def identical_adjacent_stone_slices(mask: np.ndarray) -> tuple[int, list[int]]:
    stone = np.asarray(mask) == 1
    duplicate_z = []
    for z_index in range(stone.shape[2] - 1):
        if np.any(stone[:, :, z_index]) and np.array_equal(
            stone[:, :, z_index], stone[:, :, z_index + 1]
        ):
            duplicate_z.append(z_index)
    return len(duplicate_z), duplicate_z


def select_components(mask: np.ndarray) -> list[np.ndarray]:
    roi_union = mask > 0
    labeled, component_count = ndimage.label(
        roi_union, structure=ndimage.generate_binary_structure(3, 1)
    )
    if not component_count:
        return []

    voxel_volume = float(np.prod(TARGET_SPACING))
    voxel_counts = np.bincount(labeled.ravel(), minlength=component_count + 1)
    component_ids = np.flatnonzero(
        voxel_counts[1:] * voxel_volume > MIN_COMPONENT_VOLUME_MM3
    ) + 1
    if not len(component_ids):
        return []
    component_ids = component_ids[
        np.argsort(voxel_counts[component_ids])[::-1][:2]
    ]
    return [np.argwhere(labeled == component_id) for component_id in component_ids]


def roi_records(
    image: np.ndarray,
    mask: np.ndarray,
    components: list[np.ndarray],
) -> list[dict[str, Any]]:
    components = sorted(components, key=lambda coordinates: float(coordinates[:, 0].mean()))
    sides = ("single",) if len(components) == 1 else ("L", "R")
    records = []
    for side, coordinates in zip(sides, components):
        minimum = coordinates.min(axis=0)
        maximum = coordinates.max(axis=0) + 1
        start = np.maximum(minimum - MARGIN_VOXELS, 0)
        stop = np.minimum(maximum + MARGIN_VOXELS, image.shape)
        region = tuple(slice(int(begin), int(end)) for begin, end in zip(start, stop))
        records.append(
            {
                "side": side,
                "start": start.astype(int),
                "image": image[region],
                "mask": mask[region],
            }
        )
    return records


def crop_affine(affine: np.ndarray, start: np.ndarray) -> np.ndarray:
    result = np.asarray(affine, dtype=float).copy()
    result[:3, 3] += result[:3, :3] @ start
    return result


def process_patient(task: dict[str, Any]) -> dict[str, Any]:
    started_at = time.perf_counter()
    source_root = Path(task["source_root"])
    output_root = Path(task["output_root"])
    patient = task["patient"]
    split = task["split"]
    patient_id = patient["patient_id"]

    image_nifti = nib.load(str(source_root / patient["image"]))
    mask_nifti = nib.load(str(source_root / patient["mask"]))
    if nib.aff2axcodes(image_nifti.affine) != ("R", "A", "S"):
        raise ValueError(f"{patient_id}: image orientation is not RAS")
    if image_nifti.shape != mask_nifti.shape or not np.allclose(
        image_nifti.affine, mask_nifti.affine
    ):
        raise ValueError(f"{patient_id}: image/mask geometry differs")

    original_mask = np.asanyarray(mask_nifti.dataobj)
    if not set(np.unique(original_mask).tolist()).issubset({0, 1, 2}):
        raise ValueError(f"{patient_id}: unexpected input mask labels")
    stone_voxels_orig = int(np.count_nonzero(original_mask == 1))
    kidney_voxels_orig = int(np.count_nonzero(original_mask == 2))
    image = np.asanyarray(image_nifti.dataobj)
    resampled_image, resampled_mask, target_affine, fallback_components = resample_pair(
        image_nifti,
        mask_nifti,
        task["mask_mode"],
        task.get("sdt_sampling", False),
    )
    original_hu = stone_hu_statistics(image, original_mask)
    resampled_hu = stone_hu_statistics(resampled_image, resampled_mask)
    stone_voxels_resampled = int(np.count_nonzero(resampled_mask == 1))
    records = roi_records(
        resampled_image, resampled_mask, select_components(resampled_mask)
    )

    roi_entries = []
    roi_stone_total = 0
    for record in records:
        side = record["side"]
        image_filename = f"{patient_id}_{side}_img.npy"
        mask_filename = f"{patient_id}_{side}_mask.npy"
        image_output = output_root / split / image_filename
        mask_output = output_root / split / mask_filename
        np.save(image_output, record["image"], allow_pickle=False)
        np.save(mask_output, record["mask"], allow_pickle=False)
        stone_voxels_in_roi = int(np.count_nonzero(record["mask"] == 1))
        roi_stone_total += stone_voxels_in_roi
        entry = {
            "split": split,
            "patient_id": patient_id,
            "side": side,
            "image_npy": image_output.relative_to(output_root).as_posix(),
            "mask_npy": mask_output.relative_to(output_root).as_posix(),
            "roi_shape": list(record["image"].shape),
            "has_stone": bool(stone_voxels_in_roi),
            "stone_voxels_in_roi": stone_voxels_in_roi,
        }
        roi_entries.append(entry)

        if task["save_debug"]:
            debug_image = output_root / "debug_nifti" / f"{patient_id}_{side}_img.nii.gz"
            debug_mask = output_root / "debug_nifti" / f"{patient_id}_{side}_mask.nii.gz"
            roi_affine = crop_affine(target_affine, record["start"])
            nib.save(
                nib.Nifti1Image(record["image"], roi_affine),
                str(debug_image),
            )
            nib.save(
                nib.Nifti1Image(record["mask"], roi_affine),
                str(debug_mask),
            )

    warnings = []
    if stone_voxels_orig > 0 and stone_voxels_resampled == 0:
        warnings.append("STONE_DISAPPEARED_AFTER_RESAMPLING")
    if roi_stone_total < stone_voxels_resampled:
        warnings.append("STONE_CROPPED_OUTSIDE_ROI")
    if (
        warnings
        and kidney_voxels_orig == 0
        and stone_voxels_orig > 0
    ):
        warnings.append("KIDNEY_MASK_MISSING")

    if task["exclude_cropped_stone_patients"] and roi_stone_total < stone_voxels_resampled:
        for entry in roi_entries:
            (output_root / entry["image_npy"]).unlink()
            (output_root / entry["mask_npy"]).unlink()
            if task["save_debug"]:
                (output_root / "debug_nifti" / f"{entry['patient_id']}_{entry['side']}_img.nii.gz").unlink(
                    missing_ok=True
                )
                (output_root / "debug_nifti" / f"{patient_id}_{entry['side']}_mask.nii.gz").unlink(
                    missing_ok=True
                )
        roi_entries = []
        roi_stone_total = 0

    original_voxel_volume = float(
        np.prod(mask_nifti.header.get_zooms()[:3])
    )
    resampled_voxel_volume = float(np.prod(TARGET_SPACING))
    stone_volume_orig = stone_voxels_orig * original_voxel_volume
    stone_volume_resampled = stone_voxels_resampled * resampled_voxel_volume
    stone_volume_ratio = (
        stone_volume_resampled / stone_volume_orig
        if stone_volume_orig > 0
        else float("nan")
    )
    duplicate_z_count, _ = identical_adjacent_stone_slices(resampled_mask)
    return {
        "split": split,
        "patient_id": patient_id,
        "stone_voxels_orig": stone_voxels_orig,
        "stone_voxels_resampled": stone_voxels_resampled,
        "stone_voxels_in_roi": roi_stone_total,
        "kidney_voxels_orig": kidney_voxels_orig,
        "largest_stone_mm3_orig": float(patient.get("largest_stone_mm3", float("nan"))),
        "stone_volume_mm3_orig": stone_volume_orig,
        "stone_volume_mm3_resampled": stone_volume_resampled,
        "stone_volume_ratio": stone_volume_ratio,
        "identical_adjacent_stone_z_pairs": duplicate_z_count,
        "sdt_fallback_components": fallback_components,
        "stone_mean_hu_orig": original_hu["stone_mean_hu"],
        "stone_max_hu_orig": original_hu["stone_max_hu"],
        "stone_hu_gt_130_percent_orig": original_hu["stone_hu_gt_130_percent"],
        "stone_mean_hu_resampled": resampled_hu["stone_mean_hu"],
        "stone_max_hu_resampled": resampled_hu["stone_max_hu"],
        "stone_hu_gt_130_percent_resampled": resampled_hu[
            "stone_hu_gt_130_percent"
        ],
        "roi_count": len(roi_entries),
        "warnings": ";".join(warnings),
        "roi_entries": roi_entries,
        "processing_time_sec": time.perf_counter() - started_at,
        "excluded_cropped": bool(
            task["exclude_cropped_stone_patients"]
            and "STONE_CROPPED_OUTSIDE_ROI" in warnings
        ),
    }


def write_outputs(
    output: Path,
    results: list[dict[str, Any]],
    source_manifest: Path,
    mask_mode: str,
    sdt_sampling: bool,
) -> None:
    roi_entries = [
        entry for result in results for entry in result["roi_entries"]
    ]
    manifest = {
        "source_manifest": portable_path(source_manifest, output),
        "target_spacing_mm": list(TARGET_SPACING),
        "margin_voxels": list(MARGIN_VOXELS),
        "minimum_component_volume_mm3": MIN_COMPONENT_VOLUME_MM3,
        "mask_resampling_mode": mask_mode,
        "sdt_distance_space": "physical" if sdt_sampling else "index",
        "roi_count": len(roi_entries),
        "warnings": sum(bool(result["warnings"]) for result in results),
        "excluded_cropped_patients": [
            result["patient_id"] for result in results if result["excluded_cropped"]
        ],
        "rois": roi_entries,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    columns = (
        "split",
        "patient_id",
        "stone_voxels_orig",
        "stone_voxels_resampled",
        "stone_voxels_in_roi",
        "roi_count",
        "warnings",
        "kidney_voxels_orig",
        "largest_stone_mm3_orig",
        "stone_volume_mm3_orig",
        "stone_volume_mm3_resampled",
        "stone_volume_ratio",
        "identical_adjacent_stone_z_pairs",
        "sdt_fallback_components",
        "processing_time_sec",
        "stone_mean_hu_orig",
        "stone_max_hu_orig",
        "stone_hu_gt_130_percent_orig",
        "stone_mean_hu_resampled",
        "stone_max_hu_resampled",
        "stone_hu_gt_130_percent_resampled",
    )
    with (output / "preprocessing_report.csv").open(
        "w", newline="", encoding="utf-8"
    ) as report:
        writer = csv.DictWriter(report, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: result[column] for column in columns} for result in results)


def preprocess(
    source_manifest: Path,
    output: Path,
    workers: int | None = None,
    mask_mode: str = "nearest",
    patient_ids: tuple[str, ...] = (),
    exclude_cropped_stone_patients: bool = False,
    sdt_sampling: bool = False,
) -> list[dict[str, Any]]:
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    source_root = source_manifest.parent
    if manifest.get("output_orientation") != "RAS":
        raise ValueError("Source manifest must describe RAS data")

    tasks = []
    requested_ids = set(patient_ids)
    discovered_ids = {
        patient["patient_id"]
        for split in SPLITS
        for patient in manifest["splits"][split]
    }
    missing_ids = requested_ids - discovered_ids
    if missing_ids:
        raise ValueError(f"Patients not found in source manifest: {', '.join(sorted(missing_ids))}")
    for split in SPLITS:
        for patient in manifest["splits"][split]:
            if requested_ids and patient["patient_id"] not in requested_ids:
                continue
            tasks.append(
                {
                    "source_root": source_root,
                    "output_root": output,
                    "split": split,
                    "patient": patient,
                    "save_debug": (
                        patient["patient_id"] in DEBUG_PATIENT_IDS
                        or (bool(requested_ids) and patient["patient_id"] in requested_ids)
                    ),
                    "mask_mode": mask_mode,
                    "sdt_sampling": sdt_sampling,
                    "exclude_cropped_stone_patients": exclude_cropped_stone_patients,
                }
            )
    expected = (
        len(requested_ids)
        if requested_ids
        else sum(len(manifest["splits"][split]) for split in SPLITS)
    )
    if len(tasks) != expected:
        raise ValueError(f"Invalid source manifest task count: {len(tasks)} vs {expected}")

    output.mkdir(parents=True)
    for split in SPLITS:
        (output / split).mkdir()
    (output / "debug_nifti").mkdir()

    max_workers = workers or min(6, max(1, (os.cpu_count() or 2) - 2))
    if workers is not None and (workers < 1 or workers > 6):
        raise ValueError("workers must be between 1 and 6")
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_patient, task) for task in tasks]
        results = []
        for future in tqdm(futures, total=len(futures), unit="patient"):
            result = future.result()
            results.append(result)
            if result["warnings"]:
                print(
                    f"WARNING {result['patient_id']}: {result['warnings']} "
                    f"(orig={result['stone_voxels_orig']}, "
                    f"resampled={result['stone_voxels_resampled']}, "
                    f"roi={result['stone_voxels_in_roi']})"
                )
    results.sort(key=lambda result: (SPLITS.index(result["split"]), result["patient_id"]))
    write_outputs(output, results, source_manifest, mask_mode, sdt_sampling)
    return results


def print_summary(results: list[dict[str, Any]], elapsed_sec: float) -> None:
    stone_results = [
        result
        for result in results
        if result["stone_volume_mm3_orig"] > 0
        and np.isfinite(result["stone_volume_ratio"])
    ]
    # Same definition as the patient split: volume of the largest single
    # stone (6-connected component), not the sum of all stones.
    small = [
        result for result in stone_results if result["largest_stone_mm3_orig"] <= SMALL_STONE_MAX_MM3
    ]
    other = [
        result for result in stone_results if result["largest_stone_mm3_orig"] > SMALL_STONE_MAX_MM3
    ]

    def metric(rows: list[dict[str, Any]], key: str) -> tuple[float, float]:
        values = [float(row[key]) for row in rows if np.isfinite(row[key])]
        return (
            (float(np.mean(values)), float(np.min(values))) if values else (float("nan"), float("nan"))
        )

    small_mean, small_min = metric(small, "stone_volume_ratio")
    other_mean, other_min = metric(other, "stone_volume_ratio")
    mean_hu_orig = np.nanmean(
        [result["stone_mean_hu_orig"] for result in results]
    )
    mean_hu_res = np.nanmean(
        [result["stone_mean_hu_resampled"] for result in results]
    )
    pct_hu_orig = np.nanmean(
        [result["stone_hu_gt_130_percent_orig"] for result in results]
    )
    pct_hu_res = np.nanmean(
        [result["stone_hu_gt_130_percent_resampled"] for result in results]
    )
    rois_per_split = {
        split: sum(
            result["roi_count"] for result in results if result["split"] == split
        )
        for split in SPLITS
    }
    warnings = [
        f"{result['patient_id']}: {result['warnings']}"
        for result in results
        if result["warnings"]
    ]
    print("\nSDT PREPROCESSING SUMMARY")
    print(f"Total time: {elapsed_sec:.1f} sec")
    print(
        f"Small stones volume ratio: mean={small_mean:.6f}, min={small_min:.6f}"
    )
    print(
        f"Other stones volume ratio: mean={other_mean:.6f}, min={other_min:.6f}"
    )
    print(
        f"Stone mean HU: orig={mean_hu_orig:.3f}, "
        f"resampled={mean_hu_res:.3f}"
    )
    print(
        f"Stone HU > 130: orig={pct_hu_orig:.3f}%, "
        f"resampled={pct_hu_res:.3f}%"
    )
    print(
        "Identical adjacent stone Z pairs: "
        f"{sum(result['identical_adjacent_stone_z_pairs'] for result in results)}"
    )
    print(
        "SDT fallback components: "
        f"{sum(result['sdt_fallback_components'] for result in results)}"
    )
    print(f"ROIs per split: {rois_per_split}")
    print(f"Warnings ({len(warnings)}):")
    for warning in warnings:
        print(f"  - {warning}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, help="Number of worker processes")
    parser.add_argument(
        "--mask-mode",
        choices=("nearest", "soft-classwise", "sdt"),
        default="nearest",
        help="Mask resampling: nearest, per-class linear at 0.5, or signed distance",
    )
    parser.add_argument(
        "--patient",
        action="append",
        default=[],
        help="Process only this patient ID; repeat to process several patients",
    )
    parser.add_argument(
        "--exclude-cropped-stone-patients",
        action="store_true",
        help="Remove all ROIs of patients with cropped stone warnings",
    )
    parser.add_argument(
        "--sdt-physical-space",
        action="store_true",
        help="Use physical header spacing in SDT; default is symmetric index space",
    )
    args = parser.parse_args()
    started_at = time.perf_counter()
    try:
        results = preprocess(
            args.source_manifest,
            args.output,
            args.workers,
            args.mask_mode,
            tuple(args.patient),
            args.exclude_cropped_stone_patients,
            args.sdt_physical_space,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(
        f"Processed {len(results)} patients and "
        f"{sum(result['roi_count'] for result in results)} ROIs; "
        f"warnings: {sum(bool(result['warnings']) for result in results)}"
    )
    print_summary(results, time.perf_counter() - started_at)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
