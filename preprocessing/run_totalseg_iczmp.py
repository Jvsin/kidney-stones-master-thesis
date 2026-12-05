"""Run TotalSegmentator (task ``total``) on the ICZMP RAS volumes.

Run it with the separate TotalSegmentator environment:

    .venv-totalseg\\Scripts\\python preprocessing\\run_totalseg_iczmp.py

Patients come from ``datasets/iczmp/patients.json`` (18, duplicates excluded).
For each one a multilabel mask is saved to
``datasets/iczmp/totalseg/PacN/PacN_totalseg.nii.gz`` on the same RAS grid as
the image. Finished patients are skipped, so an interrupted run can simply be
started again. ``summary.json`` lists kidney volumes and warnings for step 2.

Weights, config and temporary files are kept on drive D: (``.cache``), because
TotalSegmentator would otherwise write to the user profile on C:.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
DEFAULT_SOURCE = ROOT / "datasets" / "iczmp"

# Labels of the multilabel output of task "total" (TotalSegmentator v2).
KIDNEY_LABELS = {"kidney_right": 2, "kidney_left": 3}
OTHER_LABELS_TO_REPORT = {"urinary_bladder": 21}
# Plausible kidney volume range in ml (Pac5 is a child: ~40 ml per kidney).
KIDNEY_VOLUME_ML = (20.0, 400.0)


def configure_environment(cache: Path = CACHE) -> None:
    """Point TotalSegmentator and temporary files at the project cache."""
    (cache / "totalsegmentator").mkdir(parents=True, exist_ok=True)
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TOTALSEG_HOME_DIR", str(cache / "totalsegmentator"))
    for name in ("TMP", "TEMP", "TMPDIR"):
        os.environ[name] = str(cache / "tmp")


def disable_usage_stats(home: Path) -> None:
    config = home / "config.json"
    if config.is_file():
        data = json.loads(config.read_text(encoding="utf-8"))
        if data.get("send_usage_stats", True):
            data["send_usage_stats"] = False
            config.write_text(json.dumps(data, indent=4), encoding="utf-8")


def load_tasks(source: Path, output: Path, patients: list[str] | None) -> list[dict[str, Path | str]]:
    manifest = json.loads((source / "patients.json").read_text(encoding="utf-8"))
    entries = manifest["splits"]["test"]
    known = {p["patient_id"] for p in entries}
    if patients:
        unknown = sorted(set(patients) - known)
        if unknown:
            raise ValueError(f"Not in patients.json: {', '.join(unknown)}")
        entries = [p for p in entries if p["patient_id"] in patients]
    tasks = []
    for entry in entries:
        pid = entry["patient_id"]
        image = source / "preprocessed_ras" / Path(entry["image"].replace("\\", "/"))
        if not image.is_file():
            raise ValueError(f"{pid}: image not found: {image}")
        tasks.append({"patient_id": pid, "image": image, "mask": output / pid / f"{pid}_totalseg.nii.gz"})
    return tasks


def check_mask(image_path: Path, mask_path: Path) -> dict[str, Any]:
    """Geometry check and kidney volumes of a finished mask."""
    import nibabel as nib
    import numpy as np

    image = nib.load(str(image_path))
    mask = nib.load(str(mask_path))
    if image.shape != mask.shape or not np.allclose(image.affine, mask.affine, atol=1e-4):
        raise ValueError(f"Mask geometry differs from image: {mask.shape} vs {image.shape}")
    data = np.asarray(mask.dataobj)
    voxel_ml = float(np.prod(image.header.get_zooms()[:3])) / 1000.0
    volumes = {
        name: round(float(np.count_nonzero(data == label)) * voxel_ml, 1)
        for name, label in {**KIDNEY_LABELS, **OTHER_LABELS_TO_REPORT}.items()
    }
    warnings = []
    for name in KIDNEY_LABELS:
        low, high = KIDNEY_VOLUME_ML
        if volumes[name] == 0:
            warnings.append(f"{name} missing")
        elif not low <= volumes[name] <= high:
            warnings.append(f"{name} volume {volumes[name]} ml outside {low}-{high} ml")
    return {"volumes_ml": volumes, "warnings": warnings}


def run(source: Path, output: Path, patients: list[str] | None, overwrite: bool, device: str) -> dict[str, Any]:
    configure_environment()
    disable_usage_stats(Path(os.environ["TOTALSEG_HOME_DIR"]))
    from totalsegmentator.python_api import totalsegmentator  # after env setup

    tasks = load_tasks(source, output, patients)
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    summary.setdefault("task", "total")
    summary.setdefault("patients", {})

    for number, task in enumerate(tasks, start=1):
        pid, image, mask = task["patient_id"], task["image"], task["mask"]
        prefix = f"[{number}/{len(tasks)}] {pid}"
        if mask.is_file() and not overwrite:
            print(f"{prefix}: already done, skipping")
        else:
            mask.parent.mkdir(parents=True, exist_ok=True)
            partial = mask.with_name(mask.name.replace(".nii.gz", ".partial.nii.gz"))
            print(f"{prefix}: segmenting {image.name} ...", flush=True)
            start = time.time()
            totalsegmentator(str(image), str(partial), ml=True, task="total", device=device, quiet=True)
            partial.replace(mask)  # only complete masks get the final name
            summary["patients"].setdefault(pid, {})["seconds"] = round(time.time() - start, 1)
            print(f"{prefix}: done in {time.time() - start:.0f} s", flush=True)
        result = check_mask(image, mask)
        entry = summary["patients"].setdefault(pid, {})
        entry.update({"mask": str(mask.relative_to(output)), **result})
        for warning in result["warnings"]:
            print(f"{prefix}: WARNING {warning}")
        output.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary["patients"] = dict(sorted(summary["patients"].items(), key=lambda kv: int(kv[0][3:])))
    summary["labels"] = {**KIDNEY_LABELS, **OTHER_LABELS_TO_REPORT}
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_SOURCE / "totalseg")
    parser.add_argument("--patient", nargs="+", help="Only these patients, e.g. --patient Pac5 Pac10")
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing masks")
    parser.add_argument("--device", default="gpu", help="gpu, cpu or gpu:N")
    args = parser.parse_args()
    try:
        summary = run(args.source, args.output, args.patient, args.overwrite, args.device)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    flagged = {pid: p["warnings"] for pid, p in summary["patients"].items() if p.get("warnings")}
    print(f"\nMasks: {len(summary['patients'])}, with warnings: {len(flagged)}")
    for pid, warnings in flagged.items():
        print(f"  {pid}: {'; '.join(warnings)}")
    print(f"Summary: {args.output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
