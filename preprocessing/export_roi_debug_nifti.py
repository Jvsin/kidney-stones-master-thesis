"""Export deterministic random ROI samples from an existing ROI manifest."""

import argparse
import csv
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.dataset_paths import resolve_manifest_path  # noqa: E402
from preprocessing.preprocess_chinese_roi import (  # noqa: E402
    crop_affine,
    resample_pair,
    roi_records,
    select_components,
)


DEFAULT_ROI_MANIFEST = ROOT / "datasets" / "chinese" / "preprocessed_roi_sdt" / "manifest.json"


def select_patients(manifest: dict[str, Any], count: int, seed: int) -> list[str]:
    with_stones: dict[str, set[str]] = {split: set() for split in ("train", "val", "test")}
    for roi in manifest["rois"]:
        if roi["has_stone"]:
            with_stones[roi["split"]].add(roi["patient_id"])

    rng = random.Random(seed)
    selected = []
    for split in ("train", "val", "test"):
        candidates = sorted(with_stones[split])
        if len(candidates) < count:
            raise ValueError(
                f"{split} contains only {len(candidates)} patients with stones; requested {count}"
            )
        selected.extend(rng.sample(candidates, count))
    return selected


def export_patient(task: dict[str, Any]) -> list[str]:
    source_root = Path(task["source_root"])
    output_root = Path(task["output_root"])
    patient = task["patient"]
    patient_id = patient["patient_id"]
    image = nib.load(str(source_root / patient["image"]))
    mask = nib.load(str(source_root / patient["mask"]))
    resampled_image, resampled_mask, affine, _ = resample_pair(
        image, mask, task["mask_mode"], task["sdt_sampling"]
    )
    records = roi_records(
        resampled_image, resampled_mask, select_components(resampled_mask)
    )
    written = []
    for record in records:
        roi_affine = crop_affine(affine, record["start"])
        image_path = output_root / f"{patient_id}_{record['side']}_img.nii.gz"
        mask_path = output_root / f"{patient_id}_{record['side']}_mask.nii.gz"
        if image_path.exists() or mask_path.exists():
            continue
        nib.save(nib.Nifti1Image(record["image"], roi_affine), str(image_path))
        nib.save(nib.Nifti1Image(record["mask"], roi_affine), str(mask_path))
        written.append(image_path.name)
    return written


def export_debug(
    roi_manifest_path: Path,
    count: int,
    seed: int,
    workers: int | None,
) -> tuple[list[str], Path]:
    roi_manifest = json.loads(roi_manifest_path.read_text(encoding="utf-8"))
    selected = select_patients(roi_manifest, count, seed)
    source_manifest_path = resolve_manifest_path(
        roi_manifest_path.parent, roi_manifest["source_manifest"]
    )
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_root = source_manifest_path.parent
    output_root = roi_manifest_path.parent / "debug_nifti"
    output_root.mkdir(exist_ok=True)

    by_id = {
        patient["patient_id"]: (split, patient)
        for split, patients in source_manifest["splits"].items()
        for patient in patients
        if patient["patient_id"] in selected
    }
    tasks = [
        {
            "source_root": source_root,
            "output_root": output_root,
            "split": by_id[patient_id][0],
            "patient": by_id[patient_id][1],
            "mask_mode": roi_manifest["mask_resampling_mode"],
            "sdt_sampling": roi_manifest.get("sdt_distance_space") == "physical",
        }
        for patient_id in selected
    ]
    max_workers = workers or min(4, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(export_patient, task) for task in tasks]
        written = []
        for future in tqdm(futures, total=len(futures), unit="patient"):
            written.extend(future.result())

    selection_path = output_root / f"selection_seed_{seed}.csv"
    with selection_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=("split", "patient_id"))
        writer.writeheader()
        for patient_id in selected:
            writer.writerow({"split": by_id[patient_id][0], "patient_id": patient_id})
    return written, selection_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_ROI_MANIFEST)
    parser.add_argument("--count-per-split", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    written, selection_path = export_debug(
        args.manifest,
        args.count_per_split,
        args.seed,
        args.workers,
    )
    print(f"Exported {len(written)} debug NIfTI files")
    print(f"Selection report: {selection_path}")


if __name__ == "__main__":
    main()
