"""Resample Barlicki CT volumes and extract kidney ROIs exactly like the Chinese set.

Step 4 of ``datasets/barlicki/PLAN.md``. Same parameters and code as the Chinese
and ICZMP sets (functions of ``preprocess_chinese_roi.py`` and
``preprocess_iczmp_roi.py``): spacing ``(0.75, 0.75, 1.25)`` mm, linear CT
resampling with -1024 padding, kidney mask resampled by index-space SDT, ROI =
bounding box of the largest connected part of each kidney + margin
``(27, 27, 16)`` voxels, kidneys of 15 ml or less get no ROI.

Input: ``02_konwersja_nifti_ras/`` (images), ``03_segmentacja_nerek_totalseg/``
(kidney labels 2 = right, 3 = left) and its ``roi_overrides.json`` (manual
kidney boxes drawn in ``tools/view_totalseg_barlicki.py``; none so far).
Folder layout: ``preprocessing/barlicki_paths.py``.

Output ``datasets/barlicki/04_wycinanie_roi_nerek/``:

* ``unassigned/Kamica_nerkowa_N_{R,L}_img.npy`` (HU, int16) and ``_mask.npy``
  (uint8: 2 = kidney, no stones yet), axes X, Y, Z of the resampled RAS volume;
* ``debug_nifti/`` – the same ROIs as NIfTI with the correct affine;
* ``manifest.json`` (format of ``chinese/preprocessed_roi_sdt``, readable by
  ``scripts/mask_editor.py --split all``) and ``preprocessing_report.csv``.

All ROIs are in ``unassigned/`` (manifest ``split = "unassigned"``): the patient
split is provisional and will be decided after the stone masks (step 6), so file
paths and mask-editor review keys must not depend on it. Patients excluded in
``tools/split_barlicki.py`` (134) are skipped.

    python preprocessing\\preprocess_barlicki_roi.py
    python preprocessing\\preprocess_barlicki_roi.py --patient 31 --patient 11 --output <test dir>
    python preprocessing\\preprocess_barlicki_roi.py --update --patient 11   # after a manual ROI

``--update`` recomputes only the given patients inside an existing output and
refuses to touch ROIs whose masks already contain drawn stones.
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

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
from preprocessing.preprocess_iczmp_roi import (  # noqa: E402
    EDITOR_BACKUP_DIRNAME,
    LABEL_KIDNEY,
    SIDES,
    crop_box,
    extent_to_target,
    largest_component,
)
from preprocessing import barlicki_paths as paths  # noqa: E402
from preprocessing.dataset_paths import portable_path  # noqa: E402
from tools.split_barlicki import EXCLUDED_PATIENTS  # noqa: E402

SPLIT = "unassigned"
# Stones described outside the kidneys: not inside any kidney ROI (decision: keep
# the patient, kidney ROIs only; see "Pacjenci szczególni" in PLAN.md).
STONES_OUTSIDE_KIDNEYS = {
    "Kamica_nerkowa_51": "złóg w moczowodzie prawym 7x6x9 mm (poniżej skrzyżowania z naczyniami biodrowymi)",
    "Kamica_nerkowa_78": "złóg 5x7 mm w środkowej części moczowodu prawego (ok. 10 cm od pęcherza)",
    "Kamica_nerkowa_81": "złóg 6x3,5 mm w moczowodzie lewym, 4-5 cm od miedniczki",
    "Kamica_nerkowa_119": "złóg 7x5 mm w skrzepie w pęcherzu moczowym",
    "Kamica_nerkowa_128": "złóg 6 mm w moczowodzie lewym, ok. 4 cm od pęcherza",
}
REPORT_COLUMNS = ("patient_id", "roi_count", "sides", "kidney_right_ml", "kidney_left_ml", "manual_sides",
                  "source_spacing_mm", "roi_shapes", "roi_min_hu", "touches_volume_edge", "warnings",
                  "processing_time_sec")


def patient_number(patient_id: str) -> int:
    return int(patient_id.rsplit("_", 1)[-1])


def process_patient(task: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    ras, totalseg, output = Path(task["ras"]), Path(task["totalseg"]), Path(task["output"])
    record, overrides = task["record"], task["overrides"]
    pid = record["patient_id"]

    image = nib.load(str(ras / record["image"]))
    seg = nib.load(str(totalseg / pid / f"{pid}_totalseg.nii.gz"))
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

    entries, warnings, kidney_ml, edges = [], [], {}, []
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
                if kidney_ml[name] > 0:
                    warnings.append(f"{name.upper()}_BELOW_{min_ml:g}ML ({kidney_ml[name]} ml): no ROI")
                continue
            coordinates = np.argwhere(component)
            low, high = coordinates.min(axis=0), coordinates.max(axis=0)
            kidney_source = "totalsegmentator"
        start, stop = crop_box(low, high, res_image.shape)
        # Kidney closer to the volume border than the margin: the ROI is clipped there.
        clipped = [axis for axis, (a, b, lo, hi) in enumerate(zip(start, stop, low, high))
                   if lo - MARGIN_VOXELS[axis] < 0 or hi + 1 + MARGIN_VOXELS[axis] > res_image.shape[axis]]
        if clipped:
            edges.append(f"{side}:" + "".join("XYZ"[a] for a in clipped))
        region = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
        roi_image, roi_mask = res_image[region], res_mask[region]

        image_npy = output / SPLIT / f"{pid}_{side}_img.npy"
        mask_npy = output / SPLIT / f"{pid}_{side}_mask.npy"
        np.save(image_npy, roi_image, allow_pickle=False)
        np.save(mask_npy, roi_mask, allow_pickle=False)
        affine = crop_affine(target_affine, start)
        nib.save(nib.Nifti1Image(roi_image, affine), str(output / "debug_nifti" / f"{pid}_{side}_img.nii.gz"))
        nib.save(nib.Nifti1Image(roi_mask, affine), str(output / "debug_nifti" / f"{pid}_{side}_mask.nii.gz"))

        roi_entry = {
            "split": SPLIT,
            "patient_id": pid,
            "side": side,
            "image_npy": f"{SPLIT}/{image_npy.name}",
            "mask_npy": f"{SPLIT}/{mask_npy.name}",
            "roi_shape": list(roi_image.shape),
            "has_stone": False,
            "stone_voxels_in_roi": 0,
            "roi_type": "kidney",
            "kidney_source": kidney_source,
            "kidney_ml": kidney_ml.get(name),
            "roi_start_resampled": start.tolist(),
            "roi_clipped_axes": ["XYZ"[a] for a in clipped],
            "source_spacing_mm": record["spacing_mm"],
        }
        if pid in STONES_OUTSIDE_KIDNEYS:
            roi_entry["stones_outside_kidney_rois"] = STONES_OUTSIDE_KIDNEYS[pid]
        entries.append(roi_entry)

    return {
        "patient_id": pid,
        "roi_count": len(entries),
        "sides": "".join(e["side"] for e in entries),
        "kidney_ml": kidney_ml,
        "manual_sides": sorted(manual_sides),
        "source_spacing_mm": record["spacing_mm"],
        "roi_shapes": [e["roi_shape"] for e in entries],
        "roi_min_hu": [int(np.load(output / e["image_npy"], mmap_mode="r").min()) for e in entries],
        "touches_volume_edge": edges,
        "warnings": warnings,
        "roi_entries": entries,
        "seconds": round(time.perf_counter() - started, 1),
    }


def report_row(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "patient_id": r["patient_id"],
        "roi_count": r["roi_count"],
        "sides": r["sides"],
        "kidney_right_ml": r["kidney_ml"].get("kidney_right", ""),
        "kidney_left_ml": r["kidney_ml"].get("kidney_left", ""),
        "manual_sides": ";".join(r["manual_sides"]),
        "source_spacing_mm": "x".join(f"{v:g}" for v in r["source_spacing_mm"]),
        "roi_shapes": ";".join("x".join(map(str, s)) for s in r["roi_shapes"]),
        "roi_min_hu": ";".join(map(str, r["roi_min_hu"])),
        "touches_volume_edge": ";".join(r["touches_volume_edge"]),
        "warnings": ";".join(r["warnings"]),
        "processing_time_sec": r["seconds"],
    }


def check_safe_to_replace(output: Path, manifest: dict[str, Any], patients: set[str]) -> None:
    """Refuse to overwrite ROIs whose masks were already edited."""
    for entry in manifest["rois"]:
        if entry["patient_id"] not in patients:
            continue
        mask_path = output / entry["mask_npy"]
        backup = output / EDITOR_BACKUP_DIRNAME / entry["split"] / mask_path.name
        if backup.exists() or (mask_path.is_file() and (np.load(mask_path) == 1).any()):
            raise ValueError(f"{entry['patient_id']}_{entry['side']}: mask already edited; not overwriting")


def write_outputs(output: Path, results: list[dict[str, Any]], skipped: list[dict[str, str]],
                  failed: dict[str, str], previous: dict[str, Any] | None, ras: Path = paths.RAS,
                  totalseg: Path = paths.TOTALSEG) -> dict[str, Any]:
    updated = {r["patient_id"] for r in results} | {s["patient_id"] for s in skipped} | set(failed)
    rows = [report_row(r) for r in results]
    rois = [e for r in results for e in r["roi_entries"]]
    warnings = {r["patient_id"]: r["warnings"] for r in results if r["warnings"]}
    edges = {r["patient_id"]: r["touches_volume_edge"] for r in results if r["touches_volume_edge"]}
    if previous:
        rows += [row for row in previous["rows"] if row["patient_id"] not in updated]
        rois += [e for e in previous["manifest"]["rois"] if e["patient_id"] not in updated]
        warnings.update({k: v for k, v in previous["manifest"]["warnings"].items() if k not in updated})
        edges.update({k: v for k, v in previous["manifest"]["rois_clipped_by_volume_edge"].items()
                      if k not in updated})
        skipped = skipped + [s for s in previous["manifest"]["skipped_patients"] if s["patient_id"] not in updated]
    rows.sort(key=lambda row: patient_number(row["patient_id"]))
    rois.sort(key=lambda e: (patient_number(e["patient_id"]), e["side"]))
    patients = sorted({e["patient_id"] for e in rois}, key=patient_number)
    manifest = {
        "dataset": "barlicki",
        "source_ras_manifest": portable_path(ras / "manifest.json", output),
        "kidney_masks": f"TotalSegmentator task 'total' ({portable_path(totalseg, output)}), "
                        "labels 2 (right) / 3 (left) -> 2",
        "target_spacing_mm": list(TARGET_SPACING),
        "margin_voxels": list(MARGIN_VOXELS),
        "minimum_component_volume_mm3": MIN_COMPONENT_VOLUME_MM3,
        "mask_resampling_mode": "sdt",
        "sdt_distance_space": "index",
        "array_axes": "X, Y, Z of the resampled RAS volume (as in the Chinese set)",
        "split_note": "split = 'unassigned' for every ROI: the patient split is decided after the stone "
                      "masks (PLAN.md step 6); open in scripts/mask_editor.py with --split all",
        "stone_masks": "none yet - draw with scripts/mask_editor.py",
        "patients": len(patients),
        "roi_count": len(rois),
        "skipped_patients": sorted(skipped, key=lambda s: patient_number(s["patient_id"])),
        "failed_patients": failed,
        "warnings": dict(sorted(warnings.items(), key=lambda kv: patient_number(kv[0]))),
        "rois_clipped_by_volume_edge": dict(sorted(edges.items(), key=lambda kv: patient_number(kv[0]))),
        "stones_outside_kidney_rois": STONES_OUTSIDE_KIDNEYS,
        "rois": rois,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    with (output / "preprocessing_report.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def preprocess(ras: Path, totalseg: Path, output: Path, workers: int, patients: tuple[str, ...], update: bool) -> dict[str, Any]:
    wanted = {p if p.startswith("Kamica") else f"Kamica_nerkowa_{p}" for p in patients}
    previous = None
    if update:
        if not wanted:
            raise ValueError("--update needs at least one --patient")
        if not (output / "manifest.json").is_file():
            raise ValueError(f"--update needs an existing output with manifest.json: {output}")
        with (output / "preprocessing_report.csv").open(encoding="utf-8", newline="") as handle:
            previous = {"manifest": json.loads((output / "manifest.json").read_text(encoding="utf-8")),
                        "rows": list(csv.DictReader(handle))}
        check_safe_to_replace(output, previous["manifest"], wanted)
    elif output.exists():
        raise ValueError(f"Output directory already exists: {output} (use --update --patient ...)")

    records = json.loads((ras / "manifest.json").read_text(encoding="utf-8"))["patients"]
    known = {r["patient_id"] for r in records}
    unknown = wanted - known
    if unknown:
        raise ValueError(f"Not in the RAS manifest: {', '.join(sorted(unknown))}")
    overrides_path = totalseg / paths.ROI_OVERRIDES.name
    overrides = json.loads(overrides_path.read_text(encoding="utf-8")) if overrides_path.is_file() else {}
    excluded = {f"Kamica_nerkowa_{n}": reason for n, reason in EXCLUDED_PATIENTS.items()}

    skipped, tasks = [], []
    for record in sorted(records, key=lambda r: patient_number(r["patient_id"])):
        pid = record["patient_id"]
        if wanted and pid not in wanted:
            continue
        if pid in excluded:
            skipped.append({"patient_id": pid, "reason": excluded[pid]})
            continue
        if not (totalseg / pid / f"{pid}_totalseg.nii.gz").is_file():
            skipped.append({"patient_id": pid, "reason": "no TotalSegmentator mask"})
            continue
        tasks.append({"ras": str(ras), "totalseg": str(totalseg), "output": str(output), "record": record,
                      "overrides": overrides.get(pid, {})})

    if update:
        for pid in wanted:
            for path in list((output / SPLIT).glob(f"{pid}_*.npy")) + list((output / "debug_nifti").glob(f"{pid}_*")):
                path.unlink()
    else:
        (output / SPLIT).mkdir(parents=True)
        (output / "debug_nifti").mkdir()

    results, failed = [], {}
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_patient, t): t["record"]["patient_id"] for t in tasks}
        for number, future in enumerate(as_completed(futures), start=1):
            pid = futures[future]
            try:
                r = future.result()
            except Exception as exc:  # keep the other patients running, report at the end
                failed[pid] = f"{type(exc).__name__}: {exc}"
                print(f"[{number}/{len(tasks)}] {pid}: FAILED {failed[pid]}", flush=True)
                continue
            extra = []
            if r["warnings"]:
                extra.append("WARNING " + "; ".join(r["warnings"]))
            if r["touches_volume_edge"]:
                extra.append("ROI clipped by volume edge " + ",".join(r["touches_volume_edge"]))
            print(f"[{number}/{len(tasks)}] {pid}: ROIs {r['sides'] or '-'} {r['roi_shapes']} {r['seconds']} s "
                  f"(total {(time.time() - start) / 60:.0f} min) " + "  ".join(extra), flush=True)
            results.append(r)
    return write_outputs(output, results, skipped, failed, previous, ras, totalseg)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ras", type=Path, default=paths.RAS, help="folder with manifest.json of step 1")
    parser.add_argument("--totalseg", type=Path, default=paths.TOTALSEG, help="TotalSegmentator masks (step 3)")
    parser.add_argument("--output", type=Path, default=paths.ROI)
    parser.add_argument("--workers", type=int, default=4, help="parallel patients (SDT needs a few GB each)")
    parser.add_argument("--patient", action="append", default=[], help="only this patient (number or id); repeatable")
    parser.add_argument("--update", action="store_true", help="recompute --patient inside an existing output")
    args = parser.parse_args()
    try:
        manifest = preprocess(args.ras, args.totalseg, args.output, args.workers, tuple(args.patient), args.update)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(f"\nPatients: {manifest['patients']}  ROIs: {manifest['roi_count']}  "
          f"skipped: {[s['patient_id'] for s in manifest['skipped_patients']]}  failed: {list(manifest['failed_patients'])}")
    for pid, warnings in manifest["warnings"].items():
        print(f"  {pid}: {'; '.join(warnings)}")
    for pid, edges in manifest["rois_clipped_by_volume_edge"].items():
        print(f"  {pid}: ROI clipped by volume edge {', '.join(edges)}")
    print(f"Saved: {args.output}")
    return 1 if manifest["failed_patients"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
