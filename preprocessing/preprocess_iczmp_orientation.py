"""Convert ICZMP DICOM CT series into canonical axial RAS+ NIfTI volumes.

Each ``PacN`` folder may hold several DICOM series (scouts, 5 mm and thin
reconstructions, different kernels). For every patient the script picks one
axial series, sorts its slices by position along the slice normal, so that
axis 2 runs from feet to head, and saves it as ``PacN_image.nii.gz`` in HU.

Files copied to ``stones_slices`` are matched to output slice indices by their
position, and the original ``InstanceNumber`` of every output slice is kept in
the manifest, so DICOM viewer numbering (head to feet) can be translated to
the new order.
"""

import argparse
import hashlib
import json
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom

ROOT = Path(__file__).resolve().parents[1]
MIN_SERIES_SLICES = 20
AXIAL_TOLERANCE = 1e-3
POSITION_TOLERANCE_MM = 0.05
# Kernels for bone reconstructions; soft-tissue reconstructions are preferred.
BONE_KERNEL_MARKERS = ("kosci", "bone", "fc30")

LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])

# Series chosen by hand instead of select_series(), with the reason.
SERIES_OVERRIDES = {
    "Pac14": (
        "4",
        "Soft-tissue kernel (FC18): HU noise in the liver 18 vs 79 for the bone kernel "
        "series 6, same as the Chinese set; 99 missing slices, longest gap 0.6 mm",
    ),
}


@dataclass
class SliceInfo:
    path: Path
    position: np.ndarray
    instance_number: int


@dataclass
class Series:
    uid: str
    number: str
    description: str
    folder: str
    row_cosine: np.ndarray
    column_cosine: np.ndarray
    pixel_spacing: tuple[float, float]
    shape: tuple[int, int]
    slice_thickness: float | None
    patient_position: str | None
    slices: list[SliceInfo] = field(default_factory=list)

    @property
    def normal(self) -> np.ndarray:
        return np.cross(self.row_cosine, self.column_cosine)

    def sorted_slices(self) -> list[SliceInfo]:
        """Slices ordered by increasing position along the slice normal."""
        return sorted(self.slices, key=lambda s: float(s.position @ self.normal))

    def offsets(self) -> np.ndarray:
        return np.array([float(s.position @ self.normal) for s in self.sorted_slices()])

    def step(self) -> float:
        diffs = np.diff(self.offsets())
        if len(diffs) == 0:
            raise ValueError(f"Series {self.number} has a single slice")
        return float(np.min(diffs))

    def missing_slices(self) -> int:
        offsets = self.offsets()
        expected = int(round((offsets[-1] - offsets[0]) / self.step())) + 1
        return expected - len(offsets)

    def is_bone_kernel(self) -> bool:
        description = self.description.lower()
        return any(marker in description for marker in BONE_KERNEL_MARKERS)


def _read_header(path: Path) -> pydicom.Dataset | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pydicom.dcmread(path, stop_before_pixels=True)
    except (pydicom.errors.InvalidDicomError, OSError, EOFError):
        return None


def collect_series(patient_dir: Path) -> list[Series]:
    """Group axial image slices of a patient folder by SeriesInstanceUID."""
    series: dict[str, Series] = {}
    for folder in sorted(p for p in patient_dir.iterdir() if p.is_dir()):
        if folder.name == "stones_slices":
            continue
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            ds = _read_header(path)
            if ds is None or "ImagePositionPatient" not in ds or "PixelSpacing" not in ds:
                continue
            orientation = np.array([float(v) for v in ds.ImageOrientationPatient])
            row, column = orientation[:3], orientation[3:]
            normal = np.cross(row, column)
            if abs(abs(normal[2]) - 1.0) > AXIAL_TOLERANCE:
                continue  # scouts and other non-axial images
            uid = str(ds.SeriesInstanceUID)
            if uid not in series:
                thickness = ds.get("SliceThickness")
                series[uid] = Series(
                    uid=uid,
                    number=str(ds.get("SeriesNumber", "")),
                    description=str(ds.get("SeriesDescription", "")).strip(),
                    folder=folder.name,
                    row_cosine=row,
                    column_cosine=column,
                    pixel_spacing=(float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1])),
                    shape=(int(ds.Rows), int(ds.Columns)),
                    slice_thickness=float(thickness) if thickness not in (None, "") else None,
                    patient_position=ds.get("PatientPosition"),
                )
            current = series[uid]
            if not (
                np.allclose(current.row_cosine, row, atol=AXIAL_TOLERANCE)
                and np.allclose(current.column_cosine, column, atol=AXIAL_TOLERANCE)
                and current.shape == (int(ds.Rows), int(ds.Columns))
            ):
                raise ValueError(f"Inconsistent geometry inside series {uid}: {path}")
            current.slices.append(
                SliceInfo(
                    path=path,
                    position=np.array([float(v) for v in ds.ImagePositionPatient]),
                    instance_number=int(ds.get("InstanceNumber", 0)),
                )
            )
    return [s for s in series.values() if len(s.slices) >= MIN_SERIES_SLICES]


def select_series(candidates: list[Series]) -> Series:
    """Thinnest series first, then the most complete, then a soft-tissue kernel."""
    if not candidates:
        raise ValueError("No axial CT series found")
    return min(
        candidates,
        key=lambda s: (
            round(s.step(), 3),
            s.missing_slices(),
            s.is_bone_kernel(),
            -len(s.slices),
        ),
    )


def _read_hu(path: Path) -> np.ndarray:
    ds = pydicom.dcmread(path)
    slope = float(ds.get("RescaleSlope", 1.0))
    intercept = float(ds.get("RescaleIntercept", 0.0))
    hu = ds.pixel_array.astype(np.float32) * slope + intercept
    # pixel_array is (rows, columns); NIfTI index i follows the row cosine,
    # i.e. moves along columns, so the slice has to be transposed.
    return np.round(hu).T


def build_volume(series: Series) -> tuple[nib.Nifti1Image, dict[str, Any]]:
    """Stack slices on a regular grid ordered along the slice normal.

    Missing slices inside the range are filled by linear interpolation between
    the nearest acquired neighbours and reported in the returned metadata.
    """
    slices = series.sorted_slices()
    offsets = series.offsets()
    if np.any(np.isclose(np.diff(offsets), 0.0, atol=POSITION_TOLERANCE_MM)):
        raise ValueError(f"Series {series.number} has duplicated slice positions")
    step = series.step()
    grid_positions = np.rint((offsets - offsets[0]) / step).astype(int)
    if not np.allclose(grid_positions * step, offsets - offsets[0], atol=POSITION_TOLERANCE_MM):
        raise ValueError(f"Series {series.number} slices do not lie on a regular grid")

    depth = int(grid_positions[-1]) + 1
    rows, columns = series.shape
    data = np.zeros((columns, rows, depth), dtype=np.float32)
    acquired = np.zeros(depth, dtype=bool)
    instance_numbers: list[int | None] = [None] * depth
    for slice_info, k in zip(slices, grid_positions):
        data[:, :, k] = _read_hu(slice_info.path)
        acquired[k] = True
        instance_numbers[k] = slice_info.instance_number

    interpolated = np.flatnonzero(~acquired)
    known = np.flatnonzero(acquired)
    for k in interpolated:
        upper = known[np.searchsorted(known, k)]
        lower = known[np.searchsorted(known, k) - 1]
        weight = (k - lower) / (upper - lower)
        data[:, :, k] = np.round((1 - weight) * data[:, :, lower] + weight * data[:, :, upper])

    if data.min() < np.iinfo(np.int16).min or data.max() > np.iinfo(np.int16).max:
        raise ValueError("HU values do not fit into int16")

    row_spacing, column_spacing = series.pixel_spacing
    affine_lps = np.eye(4)
    affine_lps[:3, 0] = series.row_cosine * column_spacing
    affine_lps[:3, 1] = series.column_cosine * row_spacing
    affine_lps[:3, 2] = series.normal * step
    affine_lps[:3, 3] = slices[0].position
    image = nib.Nifti1Image(data.astype(np.int16), LPS_TO_RAS @ affine_lps)
    image.header.set_xyzt_units("mm", "sec")
    metadata = {
        "slice_step_mm": step,
        "interpolated_slices": interpolated.tolist(),
        "instance_numbers": instance_numbers,
        "first_slice_position_lps": slices[0].position.tolist(),
    }
    return image, metadata


def reorient_volume(
    image: nib.spatialimages.SpatialImage,
) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    """Return the RAS+ image and the ornt transform applied to the input."""
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3D volume, got shape {image.shape}")
    source = nib.orientations.io_orientation(image.affine)
    target = nib.orientations.axcodes2ornt(("R", "A", "S"))
    transform = nib.orientations.ornt_transform(source, target)
    canonical = nib.as_closest_canonical(image)
    codes = nib.aff2axcodes(canonical.affine)
    if codes != ("R", "A", "S"):
        raise ValueError(f"Canonical RAS reorientation failed: {codes}")
    if canonical.affine[2, 2] <= 0:
        raise ValueError("Axis 2 does not run from feet to head")
    return canonical, transform


def _map_slice_axis(index: int, transform: np.ndarray, depth: int) -> int:
    """Map a slice index of the source volume through an ornt transform."""
    source_axis_2 = int(np.flatnonzero(transform[:, 0] == 2)[0])
    if source_axis_2 != 2:
        raise ValueError("Reorientation moved the slice axis; expected an axial series")
    return depth - 1 - index if transform[2, 1] < 0 else index


def map_stone_slices(stones_dir: Path, image: nib.spatialimages.SpatialImage) -> list[dict[str, Any]]:
    """Locate files from ``stones_slices`` on axis 2 of the RAS volume."""
    if not stones_dir.is_dir():
        return []
    inverse = np.linalg.inv(image.affine)
    depth = image.shape[2]
    result = []
    for path in sorted(p for p in stones_dir.rglob("*") if p.is_file()):
        ds = _read_header(path)
        if ds is None or "ImagePositionPatient" not in ds:
            continue
        lps = np.array([float(v) for v in ds.ImagePositionPatient])
        ras = LPS_TO_RAS[:3, :3] @ lps
        k = float((inverse @ np.append(ras, 1.0))[2])
        nearest = int(round(k))
        result.append(
            {
                "file": path.name,
                "series_number": str(ds.get("SeriesNumber", "")),
                "instance_number": int(ds.get("InstanceNumber", 0)),
                "z_mm": float(lps[2]),
                "z_index": nearest if 0 <= nearest < depth else None,
                "z_index_offset": round(k - nearest, 3),
            }
        )
    return sorted(result, key=lambda s: (s["z_mm"], s["series_number"]))


def series_fingerprint(series: Series) -> str:
    """md5 of the pixel data of the first, middle and last slice of a series.

    Identifies the same acquisition exported twice (e.g. under two patient
    folders with different anonymisation), independent of the series chosen.
    """
    slices = series.sorted_slices()
    digest = hashlib.md5()
    for slice_info in (slices[0], slices[len(slices) // 2], slices[-1]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            digest.update(pydicom.dcmread(slice_info.path).PixelData)
    return digest.hexdigest()


def choose_series(patient_id: str, candidates: list[Series]) -> tuple[Series, str | None]:
    if patient_id not in SERIES_OVERRIDES:
        return select_series(candidates), None
    number, reason = SERIES_OVERRIDES[patient_id]
    matches = [s for s in candidates if s.number == number]
    if len(matches) != 1:
        raise ValueError(f"Override series {number} not found (or ambiguous) for {patient_id}")
    return matches[0], reason


def process_patient(patient_dir: Path, output_dir: Path) -> dict[str, Any]:
    candidates = collect_series(patient_dir)
    series, override_reason = choose_series(patient_dir.name, candidates)
    volume, volume_meta = build_volume(series)
    result_image, transform = reorient_volume(volume)
    depth = volume.shape[2]

    instance_numbers = [None] * depth
    for k, instance in enumerate(volume_meta["instance_numbers"]):
        instance_numbers[_map_slice_axis(k, transform, depth)] = instance
    interpolated = sorted(
        _map_slice_axis(k, transform, depth) for k in volume_meta["interpolated_slices"]
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    image_path = output_dir / f"{patient_dir.name}_image.nii.gz"
    nib.save(result_image, image_path)

    data = np.asanyarray(result_image.dataobj)
    return {
        "patient_id": patient_dir.name,
        "image": str(image_path.relative_to(output_dir.parent)),
        "source_folder": series.folder,
        "series_number": series.number,
        "series_description": series.description,
        "series_selection": "override" if override_reason else "automatic",
        **({"series_override_reason": override_reason} if override_reason else {}),
        "series_fingerprints": {s.number: series_fingerprint(s) for s in candidates},
        "patient_position": series.patient_position,
        "slice_thickness_mm": series.slice_thickness,
        "other_series": [
            {
                "folder": s.folder,
                "series_number": s.number,
                "series_description": s.description,
                "slices": len(s.slices),
                "slice_step_mm": round(s.step(), 4),
                "missing_slices": s.missing_slices(),
            }
            for s in candidates
            if s is not series
        ],
        "source_orientation": list(nib.aff2axcodes(volume.affine)),
        "output_orientation": list(nib.aff2axcodes(result_image.affine)),
        "shape": list(result_image.shape),
        "spacing_mm": [float(v) for v in result_image.header.get_zooms()[:3]],
        "acquired_slices": len(series.slices),
        "interpolated_slices": interpolated,
        "z_index_to_instance_number": instance_numbers,
        "stone_slices": map_stone_slices(patient_dir / "stones_slices", result_image),
        "volume_md5": hashlib.md5(data.tobytes()).hexdigest(),
    }


def find_duplicates(patients: list[dict[str, Any]]) -> list[list[str]]:
    """Patients sharing at least one DICOM series (same pixel data)."""
    groups: dict[str, set[str]] = defaultdict(set)
    for patient in patients:
        for fingerprint in patient["series_fingerprints"].values():
            groups[fingerprint].add(patient["patient_id"])
    merged: list[set[str]] = []
    for ids in groups.values():
        if len(ids) < 2:
            continue
        for group in merged:
            if group & ids:
                group |= ids
                break
        else:
            merged.append(set(ids))
    return sorted((sorted(g, key=lambda p: int(p[3:]) if p[3:].isdigit() else p) for g in merged))


def preprocess(source: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    patient_dirs = sorted(
        (p for p in source.iterdir() if p.is_dir() and p.name.startswith("Pac")),
        key=lambda p: int(p.name[3:]),
    )
    if not patient_dirs:
        raise ValueError(f"No PacN folders in {source}")

    output.mkdir(parents=True)
    patients = []
    for patient_dir in patient_dirs:
        try:
            patients.append(process_patient(patient_dir, output / patient_dir.name))
        except (OSError, EOFError, ValueError) as exc:
            raise ValueError(f"{patient_dir.name}: preprocessing failed: {exc}") from exc
        print(f"{patient_dir.name}: {patients[-1]['shape']} "
              f"interpolated={len(patients[-1]['interpolated_slices'])}")

    duplicates = find_duplicates(patients)
    for group in duplicates:
        for patient in patients:
            if patient["patient_id"] in group:
                patient["same_acquisition_as"] = [p for p in group if p != patient["patient_id"]]

    result = {
        "source_dataset": str(source.resolve()),
        "world_coordinate_convention": "RAS+",
        "output_orientation": "RAS",
        "axis_2_index_direction": "foot-to-head (Inferior to Superior)",
        "slice_axis": 2,
        "intensity": "Hounsfield units, int16",
        "z_index_to_instance_number_note": (
            "DICOM InstanceNumber of each output slice; null for interpolated slices. "
            "Slice numbers written in info.txt are not consistent: Pac17 uses InstanceNumber, other notes use the slice index from the feet (= z); see build_iczmp_patients.py."
        ),
        "summary": {
            "patients": len(patients),
            "with_interpolated_slices": [
                p["patient_id"] for p in patients if p["interpolated_slices"]
            ],
            "same_acquisition": duplicates,
        },
        "patients": patients,
    }
    (output / "manifest.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "datasets" / "iczmp" / "original_dicoms")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "datasets" / "iczmp" / "preprocessed_ras"
    )
    args = parser.parse_args()
    try:
        result = preprocess(args.source, args.output)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved preprocessed dataset: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
