"""Convert the selected Barlicki DICOM series into canonical RAS+ NIfTI volumes.

Input: ``datasets/barlicki/01_wybor_serii_natywnej/Kamica_nerkowa_N/dicom`` (one
native series per patient, chosen by ``build_barlicki_selection.py``) and the
table ``01_wybor_serii_natywnej/pacjenci.xlsx``.

Output: ``datasets/barlicki/02_konwersja_nifti_ras/Kamica_nerkowa_N/Kamica_nerkowa_N_image.nii.gz``
(HU, int16) and ``manifest.json``. The volumes are built with the same code as
ICZMP (``preprocess_iczmp_orientation.build_volume``): slices are sorted by
position along the slice normal, so index 2 runs from feet to head regardless
of ``PatientPosition``.

Every volume is checked independently of that code: for the first, middle and
last DICOM file, random pixels are mapped from DICOM patient coordinates (LPS)
to RAS voxel indices through the NIfTI affine and their HU values must match.

Patients already converted are skipped (``--overwrite`` to redo them), so an
interrupted run can be started again.
"""

import argparse
import hashlib
from dataclasses import fields
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.preprocess_iczmp_orientation import (  # noqa: E402
    LPS_TO_RAS,
    Series,
    _map_slice_axis,
    build_volume,
    collect_series,
    reorient_volume,
)

from preprocessing import barlicki_paths as paths  # noqa: E402

DEFAULT_SOURCE = paths.SELECTION
DEFAULT_OUTPUT = paths.RAS
DEFAULT_TABLE = paths.PATIENT_TABLE
RECORD_NAME = "record.json"
CHECK_PIXELS_PER_SLICE = 200


def patient_number(patient_id: str) -> int:
    return int(patient_id.rsplit("_", 1)[-1])


class MedianStepSeries(Series):
    """Series whose slice step is the median spacing instead of the minimum.

    Positions in these headers are rounded to 0.001 mm, so the minimum spacing
    can be 2.499 mm instead of 2.5 mm; over ~180 slices the grid error then
    exceeds the tolerance of ``build_volume`` (Kamica_nerkowa_70, 89, 193).
    The grid check in ``build_volume`` and the DICOM check below still apply.
    """

    def step(self) -> float:
        diffs = np.diff(self.offsets())
        if len(diffs) == 0:
            raise ValueError(f"Series {self.number} has a single slice")
        return float(np.median(diffs))


def verify_against_dicom(image: nib.Nifti1Image, files: list[Path], seed: int) -> dict[str, Any]:
    """Compare HU of random DICOM pixels with the RAS voxels they map to."""
    data = np.asanyarray(image.dataobj)
    inverse = np.linalg.inv(image.affine)
    rng = np.random.default_rng(seed)
    checked, worst = 0, 0.0
    z_checks = []
    for path in files:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = pydicom.dcmread(path)
        hu = ds.pixel_array.astype(np.float64) * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
        origin = np.array([float(v) for v in ds.ImagePositionPatient])
        cosines = np.array([float(v) for v in ds.ImageOrientationPatient])
        row_cos, col_cos = cosines[:3], cosines[3:]
        row_mm, col_mm = (float(v) for v in ds.PixelSpacing)
        rows = rng.integers(0, ds.Rows, CHECK_PIXELS_PER_SLICE)
        cols = rng.integers(0, ds.Columns, CHECK_PIXELS_PER_SLICE)
        # DICOM: column index moves along the row cosine, row index along the column cosine.
        lps = origin + cols[:, None] * col_mm * row_cos + rows[:, None] * row_mm * col_cos
        ras = (LPS_TO_RAS[:3, :3] @ lps.T).T
        ijk = (inverse @ np.c_[ras, np.ones(len(ras))].T).T[:, :3]
        idx = np.rint(ijk).astype(int)
        if np.abs(ijk - idx).max() > 1e-3:
            raise ValueError(f"{path.name}: DICOM pixels do not fall on voxel centres")
        if (idx < 0).any() or (idx >= np.array(data.shape)).any():
            raise ValueError(f"{path.name}: DICOM pixels outside the volume")
        diff = np.abs(data[idx[:, 0], idx[:, 1], idx[:, 2]] - np.round(hu[rows, cols]))
        worst = max(worst, float(diff.max()))
        checked += len(rows)
        z_checks.append({"instance_number": int(ds.get("InstanceNumber", 0)), "z_lps_mm": float(origin[2]),
                         "z_index": int(idx[0, 2])})
    if worst > 0:
        raise ValueError(f"HU mismatch against DICOM (max |diff| = {worst})")
    return {"pixels_checked": checked, "max_abs_diff_hu": worst, "slices_checked": z_checks}


def process_patient(task: dict[str, Any]) -> dict[str, Any]:
    pid, source_dir, output_dir = task["patient_id"], Path(task["source"]), Path(task["output"])
    start = time.time()
    candidates = collect_series(source_dir)
    if len(candidates) != 1:
        raise ValueError(f"expected exactly 1 axial series in {source_dir}, found {len(candidates)}")
    series = MedianStepSeries(**{f.name: getattr(candidates[0], f.name) for f in fields(Series)})
    if task["series_uid"] and series.uid != task["series_uid"]:
        raise ValueError(f"SeriesInstanceUID {series.uid} differs from pacjenci.xlsx {task['series_uid']}")
    volume, meta = build_volume(series)
    image, transform = reorient_volume(volume)
    depth = volume.shape[2]
    instance_numbers: list[int | None] = [None] * depth
    for k, instance in enumerate(meta["instance_numbers"]):
        instance_numbers[_map_slice_axis(k, transform, depth)] = instance
    interpolated = sorted(_map_slice_axis(k, transform, depth) for k in meta["interpolated_slices"])

    by_instance = sorted(series.slices, key=lambda s: s.instance_number)
    sample = [by_instance[0].path, by_instance[len(by_instance) // 2].path, by_instance[-1].path]
    check = verify_against_dicom(image, sample, seed=patient_number(pid))

    known = [(k, n) for k, n in enumerate(instance_numbers) if n is not None]
    increasing = known[-1][1] > known[0][1]
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / f"{pid}_image.nii.gz"
    partial = output_dir / f"{pid}_image.partial.nii.gz"
    nib.save(image, partial)
    partial.replace(image_path)
    data = np.asanyarray(image.dataobj)
    record = {
        "patient_id": pid,
        "image": f"{pid}/{image_path.name}",
        "series_instance_uid": series.uid,
        "series_number": series.number,
        "series_description": series.description,
        "patient_position": series.patient_position,
        "slice_thickness_mm": series.slice_thickness,
        "source_orientation": list(nib.aff2axcodes(volume.affine)),
        "output_orientation": list(nib.aff2axcodes(image.affine)),
        "shape": list(image.shape),
        "spacing_mm": [round(float(v), 6) for v in image.header.get_zooms()[:3]],
        "acquired_slices": len(series.slices),
        "interpolated_slices": interpolated,
        "z_index_to_instance_number": instance_numbers,
        "instance_number_direction": "foot-to-head" if increasing else "head-to-foot",
        "hu_min": int(data.min()),
        "hu_max": int(data.max()),
        "dicom_check": check,
        "volume_md5": hashlib.md5(data.tobytes()).hexdigest(),
        "seconds": round(time.time() - start, 1),
    }
    (output_dir / RECORD_NAME).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def load_tasks(source: Path, output: Path, table: Path, patients: list[str] | None) -> list[dict[str, Any]]:
    rows = pd.read_excel(table, sheet_name="Pacjenci")
    uids = dict(zip(rows["Pacjent"], rows["SeriesInstanceUID (seria)"]))
    names = sorted((p.name for p in source.iterdir() if p.is_dir() and (p / "dicom").is_dir()), key=patient_number)
    missing = sorted(set(uids) - set(names), key=patient_number)
    if missing:
        raise ValueError(f"No dicom/ folder for patients in pacjenci.xlsx: {', '.join(missing)}")
    if patients:
        wanted = {p if p.startswith("Kamica") else f"Kamica_nerkowa_{p}" for p in patients}
        unknown = sorted(wanted - set(names))
        if unknown:
            raise ValueError(f"Unknown patients: {', '.join(unknown)}")
        names = [n for n in names if n in wanted]
    return [{"patient_id": n, "source": str(source / n), "output": str(output / n), "series_uid": uids.get(n)}
            for n in names]


def write_manifest(output: Path, source: Path, failures: dict[str, str]) -> dict[str, Any]:
    records = []
    for record_path in sorted(output.glob(f"*/{RECORD_NAME}"), key=lambda p: patient_number(p.parent.name)):
        records.append(json.loads(record_path.read_text(encoding="utf-8")))
    spacing_z = pd.Series([r["spacing_mm"][2] for r in records]).round(3).value_counts().sort_index()
    manifest = {
        "source_dataset": Path(source).resolve().relative_to(ROOT).as_posix(),
        "world_coordinate_convention": "RAS+",
        "output_orientation": "RAS",
        "axis_2_index_direction": "foot-to-head (Inferior to Superior)",
        "slice_axis": 2,
        "intensity": "Hounsfield units, int16 (values outside the scan field of view are -3024 or similar)",
        "z_index_to_instance_number_note": "DICOM InstanceNumber of each output slice (null for interpolated slices).",
        "summary": {
            "patients": len(records),
            "failed": failures,
            "with_interpolated_slices": [r["patient_id"] for r in records if r["interpolated_slices"]],
            "source_orientations": dict(pd.Series(["".join(r["source_orientation"]) for r in records]).value_counts()),
            "patient_positions": dict(pd.Series([str(r["patient_position"]) for r in records]).value_counts()),
            "instance_number_direction": dict(pd.Series([r["instance_number_direction"] for r in records]).value_counts()),
            "z_spacing_mm": {f"{k:g}": int(v) for k, v in spacing_z.items()},
            "dicom_pixels_checked": int(sum(r["dicom_check"]["pixels_checked"] for r in records)),
        },
        "patients": records,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=int) + "\n",
                                          encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--patient", nargs="+", help="only these patients, e.g. --patient 5 180")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true", help="convert again patients that are already done")
    args = parser.parse_args()
    try:
        tasks = load_tasks(args.source, args.output, args.table, args.patient)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if args.overwrite or not (Path(t["output"]) / RECORD_NAME).is_file()]
    print(f"{len(tasks)} patients, {len(tasks) - len(todo)} already done, converting {len(todo)}", flush=True)
    failures: dict[str, str] = {}
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_patient, t): t["patient_id"] for t in todo}
        for number, future in enumerate(as_completed(futures), start=1):
            pid = futures[future]
            try:
                r = future.result()
            except Exception as exc:  # report every patient, keep the others running
                failures[pid] = f"{type(exc).__name__}: {exc}"
                print(f"[{number}/{len(todo)}] {pid}: FAILED {failures[pid]}", flush=True)
                continue
            print(f"[{number}/{len(todo)}] {pid}: {r['shape']} spacing {r['spacing_mm']} "
                  f"{''.join(r['source_orientation'])}->RAS {r['patient_position']} "
                  f"InstanceNumber {r['instance_number_direction']} {r['seconds']} s", flush=True)
    manifest = write_manifest(args.output, args.source, failures)
    print(json.dumps(manifest["summary"], indent=2, ensure_ascii=False, default=int))
    print(f"Done in {time.time() - start:.0f} s. Manifest: {args.output / 'manifest.json'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
