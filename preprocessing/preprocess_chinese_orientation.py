"""Reorient Chinese CT volumes into canonical axial RAS+ order."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.dataset_paths import portable_path, resolve_manifest_path  # noqa: E402

DEFAULT_PREPROCESS_EXCLUSIONS = {
    "wd0097_ps": "Image/mask geometry mismatch",
    "wd0232_ps": "Image/mask geometry mismatch",
}


def reorient_volume(
    image: nib.spatialimages.SpatialImage,
) -> nib.spatialimages.SpatialImage:
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3D volume, got shape {image.shape}")

    canonical = nib.as_closest_canonical(image)
    codes = nib.aff2axcodes(canonical.affine)
    if codes != ("R", "A", "S"):
        raise ValueError(f"Canonical RAS reorientation failed: {codes}")

    result = canonical
    output_codes = nib.aff2axcodes(result.affine)
    if output_codes != ("R", "A", "S"):
        raise ValueError(f"Unexpected RAS+ orientation: {output_codes}")
    return result


def process_pair(image_path: Path, mask_path: Path, patient_dir: Path) -> dict[str, Any]:
    image = nib.load(str(image_path))
    mask = nib.load(str(mask_path))
    if image.shape != mask.shape or not np.allclose(image.affine, mask.affine):
        raise ValueError(
            f"Image/mask geometry differs: {image.shape} vs {mask.shape}"
        )

    result_image = reorient_volume(image)
    result_mask = reorient_volume(mask)
    if result_image.shape != result_mask.shape or not np.allclose(
        result_image.affine, result_mask.affine
    ):
        raise ValueError("Reoriented image/mask geometry differs")

    patient_dir.mkdir(parents=True, exist_ok=False)
    image_output = patient_dir / f"{image_path.name}"
    mask_output = patient_dir / f"{mask_path.name}"
    nib.save(result_image, image_output)
    nib.save(result_mask, mask_output)
    return {
        "patient_id": image_path.name.removesuffix("_image.nii.gz"),
        "image": image_output.relative_to(patient_dir.parents[1]).as_posix(),
        "mask": mask_output.relative_to(patient_dir.parents[1]).as_posix(),
        "original_orientation": list(nib.aff2axcodes(image.affine)),
        "output_orientation": list(nib.aff2axcodes(result_image.affine)),
        "shape": list(result_image.shape),
        "spacing_mm": [float(value) for value in result_image.header.get_zooms()[:3]],
    }


def preprocess(
    source_manifest: Path,
    output: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    if overwrite and output.exists():
        raise ValueError("Overwrite is not supported; choose a new output directory")
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")

    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    dataset = resolve_manifest_path(source_manifest.parent, manifest["dataset"])
    preprocessing_exclusions = []
    for patient_id, reason in DEFAULT_PREPROCESS_EXCLUSIONS.items():
        matches = [
            (split, patient)
            for split, patients in manifest["splits"].items()
            for patient in patients
            if patient["patient_id"] == patient_id
        ]
        if not matches:
            raise ValueError(f"Preprocessing exclusion not found in source split: {patient_id}")
        if len(matches) != 1:
            raise ValueError(f"Preprocessing exclusion is duplicated: {patient_id}")
        preprocessing_exclusions.append(
            {"patient_id": patient_id, "reason": reason, "source_split": matches[0][0]}
        )

    output.mkdir(parents=True)
    processed_splits: dict[str, list[dict[str, Any]]] = {}

    for split in ("train", "val", "test"):
        processed_splits[split] = []
        split_dir = output / split
        split_dir.mkdir()
        for patient in manifest["splits"][split]:
            if patient["patient_id"] in DEFAULT_PREPROCESS_EXCLUSIONS:
                continue
            image_path = dataset / patient["image"]
            mask_path = dataset / patient["mask"]
            patient_dir = split_dir / patient["patient_id"]
            try:
                processed = process_pair(image_path, mask_path, patient_dir)
            except (OSError, EOFError, ValueError) as exc:
                raise ValueError(
                    f"{split}/{patient['patient_id']}: preprocessing failed: {exc}"
                ) from exc
            processed.update(
                {
                    "has_stones": patient["has_stones"],
                    "stone_size_class": patient["stone_size_class"],
                    "largest_stone_voxels": patient["largest_stone_voxels"],
                    "largest_stone_mm3": patient["largest_stone_mm3"],
                }
            )
            processed_splits[split].append(processed)

    result = {
        "source_manifest": portable_path(source_manifest, output),
        "source_dataset": portable_path(dataset, output),
        "world_coordinate_convention": "RAS+",
        "output_orientation": "RAS",
        "axis_2_index_direction": "foot-to-head (Inferior to Superior)",
        "slice_axis": 2,
        "excluded_patients": manifest.get("excluded_patients", []),
        "preprocessing_excluded_patients": preprocessing_exclusions,
        "summary": {
            split: {
                "patients": len(processed_splits[split]),
                "orientation": "RAS",
            }
            for split in ("train", "val", "test")
        },
        "splits": processed_splits,
    }
    (output / "manifest.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=ROOT / "datasets" / "chinese" / "patient_splits.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets" / "chinese" / "preprocessed_ras",
    )
    args = parser.parse_args()
    try:
        result = preprocess(args.source_manifest, args.output)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved preprocessed dataset: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
