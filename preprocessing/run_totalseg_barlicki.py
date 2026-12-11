"""Run TotalSegmentator (task ``total``) on the Barlicki RAS volumes.

Run it with the separate TotalSegmentator environment:

    .venv-totalseg\\Scripts\\python preprocessing\\run_totalseg_barlicki.py
    .venv-totalseg\\Scripts\\python preprocessing\\run_totalseg_barlicki.py --split test   # main-scheme test first
    .venv-totalseg\\Scripts\\python preprocessing\\run_totalseg_barlicki.py --patient 5 180

Input: ``datasets/barlicki/preprocessed_ras/manifest.json``. For each patient a
multilabel mask is saved to
``datasets/barlicki/totalseg/Kamica_nerkowa_N/Kamica_nerkowa_N_totalseg.nii.gz``
on the same RAS grid as the image. Finished patients are skipped, so an
interrupted run can simply be started again. ``summary.json`` lists kidney and
bladder volumes and warnings. Environment handling and the mask check are
shared with ``run_totalseg_iczmp.py`` (weights and temporary files on D:).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.run_totalseg_iczmp import (  # noqa: E402
    KIDNEY_LABELS,
    OTHER_LABELS_TO_REPORT,
    check_mask,
    configure_environment,
    disable_usage_stats,
)

DATASET = ROOT / "datasets" / "barlicki"
DEFAULT_MANIFEST = DATASET / "preprocessed_ras" / "manifest.json"
DEFAULT_SPLITS = DATASET / "patient_splits.json"
DEFAULT_OUTPUT = DATASET / "totalseg"


def patient_number(patient_id: str) -> int:
    return int(patient_id.rsplit("_", 1)[-1])


def load_tasks(manifest_path: Path, output: Path, patients: list[str] | None, split: str | None,
               splits_path: Path, scheme: str) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {p["patient_id"]: p for p in manifest["patients"]}
    order = sorted(entries, key=patient_number)
    if split:
        splits = json.loads(splits_path.read_text(encoding="utf-8"))["schemes"][scheme]["splits"]
        if split not in splits:
            raise ValueError(f"No split {split!r} in scheme {scheme!r}: {', '.join(splits)}")
        order = [p["patient_id"] for p in splits[split]]
    if patients:
        wanted = [p if p.startswith("Kamica") else f"Kamica_nerkowa_{p}" for p in patients]
        unknown = sorted(set(wanted) - set(entries))
        if unknown:
            raise ValueError(f"Not in {manifest_path.name}: {', '.join(unknown)}")
        order = [p for p in order if p in wanted]
    tasks = []
    for pid in order:
        image = manifest_path.parent / entries[pid]["image"]
        if not image.is_file():
            raise ValueError(f"{pid}: image not found: {image}")
        tasks.append({"patient_id": pid, "image": image, "mask": output / pid / f"{pid}_totalseg.nii.gz"})
    return tasks


def run(tasks: list[dict[str, Any]], output: Path, overwrite: bool, device: str, fast: bool) -> dict[str, Any]:
    configure_environment()
    disable_usage_stats(Path(os.environ["TOTALSEG_HOME_DIR"]))
    from totalsegmentator.python_api import totalsegmentator  # after env setup

    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    summary.setdefault("task", "total_fast" if fast else "total")
    summary.setdefault("patients", {})

    def save():
        summary["patients"] = dict(sorted(summary["patients"].items(), key=lambda kv: patient_number(kv[0])))
        summary["labels"] = {**KIDNEY_LABELS, **OTHER_LABELS_TO_REPORT}
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    start_all = time.time()
    for number, task in enumerate(tasks, start=1):
        pid, image, mask = task["patient_id"], task["image"], task["mask"]
        prefix = f"[{number}/{len(tasks)}] {pid}"
        if mask.is_file() and not overwrite:
            print(f"{prefix}: already done, skipping", flush=True)
        else:
            mask.parent.mkdir(parents=True, exist_ok=True)
            partial = mask.with_name(mask.name.replace(".nii.gz", ".partial.nii.gz"))
            print(f"{prefix}: segmenting ...", flush=True)
            start = time.time()
            totalsegmentator(str(image), str(partial), ml=True, task="total", fast=fast, device=device, quiet=True)
            partial.replace(mask)  # only complete masks get the final name
            summary["patients"].setdefault(pid, {})["seconds"] = round(time.time() - start, 1)
            print(f"{prefix}: done in {time.time() - start:.0f} s (total {(time.time() - start_all) / 60:.0f} min)",
                  flush=True)
        result = check_mask(image, mask)
        summary["patients"].setdefault(pid, {}).update(
            {"mask": Path(mask.relative_to(output)).as_posix(), **result})
        for warning in result["warnings"]:
            print(f"{prefix}: WARNING {warning}", flush=True)
        save()
    save()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--patient", nargs="+", help="only these patients, e.g. --patient 5 180")
    parser.add_argument("--split", help="only one split of patient_splits.json, e.g. test")
    parser.add_argument("--scheme", default="main", help="split scheme for --split (main or scanner_lightspeed)")
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--overwrite", action="store_true", help="recompute existing masks")
    parser.add_argument("--device", default="gpu", help="gpu, cpu or gpu:N")
    parser.add_argument("--fast", action="store_true", help="3 mm model (faster, coarser); default: full model")
    args = parser.parse_args()
    try:
        tasks = load_tasks(args.manifest, args.output, args.patient, args.split, args.splits, args.scheme)
        summary = run(tasks, args.output, args.overwrite, args.device, args.fast)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    done = {pid: summary["patients"][pid] for pid in (t["patient_id"] for t in tasks)}
    flagged = {pid: p["warnings"] for pid, p in done.items() if p.get("warnings")}
    print(f"\nMasks: {len(done)}, with warnings: {len(flagged)}")
    for pid, warnings in flagged.items():
        print(f"  {pid}: {'; '.join(warnings)}")
    print(f"Summary: {args.output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
