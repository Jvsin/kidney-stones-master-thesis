"""Build the combined dataset Chinese + Barlicki (decision 2026-12-16) -> ``datasets/combined/``.

The split is the UNION of the existing splits (both already 70/15/15, patient-disjoint and stratified
by stone size): ``train`` = Chinese train + Barlicki ``main`` train, ``val`` = both val, ``test`` =
both test. Result for the current data: 314 / 67 / 68 patients (70 / 15 / 15 %), every size class
(none / small / medium / large) split 68-71 / 13-17 / 14-17 %. Keeping the original splits means the
combined test set is exactly Chinese test + Barlicki test, so the combined models can be compared
with the single-dataset models on the same patients, and no patient used for testing elsewhere ever
enters the combined training set.

Files are HARD LINKS to the existing ``.npy`` files (no extra disk space; a copy is made only if the
file system does not support hard links). Every ROI record gets ``source`` (``chinese`` /
``barlicki``). ``datasets/combined/`` is git-ignored (it contains Barlicki patient ids).

Run it once after the data is in place (also on the training machine, after copying the data)::

    python tools/build_combined.py            # build / update
    python tools/build_combined.py --check    # only verify an existing build
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.preprocessing import SPLITS, assert_no_patient_leakage  # noqa: E402

SOURCES = {
    "chinese": "datasets/chinese/preprocessed_roi_sdt/manifest.json",
    "barlicki": "datasets/barlicki/06_zbior_koncowy/main/manifest.json",
}
OUT = "datasets/combined"
KEEP = ("split", "patient_id", "side", "roi_shape", "has_stone", "stone_voxels_in_roi",
        "largest_stone_mm3", "stone_components", "scanner", "slice_spacing_mm", "weak")


def link_or_copy(src: Path, dst: Path) -> str:
    if dst.exists():
        if os.path.samefile(src, dst):
            return "exists"
        dst.unlink()  # stale file from an older build
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def build(root: Path, out: Path, sources: dict[str, str], check_only: bool = False) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    actions: Counter[str] = Counter()
    spacing = None
    for source, rel in sources.items():
        manifest_path = root / rel
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        spacing = spacing or manifest["target_spacing_mm"]
        if [float(v) for v in manifest["target_spacing_mm"]] != [float(v) for v in spacing]:
            raise ValueError(f"{source}: spacing {manifest['target_spacing_mm']} != {spacing}")
        for r in manifest["rois"]:
            if r["split"] not in SPLITS:
                raise ValueError(f"{source}: unknown split {r['split']!r}")
            rec = {k: r[k] for k in KEEP if k in r}
            rec["source"] = source
            for key in ("image_npy", "mask_npy"):
                src_file = manifest_path.parent / r[key]
                name = Path(r[key]).name
                rec[key] = f"{r['split']}/{name}"
                dst_file = out / rec[key]
                if check_only:
                    actions["ok" if dst_file.exists() and os.path.samefile(src_file, dst_file) else "MISSING"] += 1
                else:
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    actions[link_or_copy(src_file, dst_file)] += 1
            records.append(rec)
    # patient ids must not collide between the datasets; no patient in two splits
    names = Counter(r["image_npy"] for r in records)
    if any(c > 1 for c in names.values()):
        raise ValueError("file name collision between the datasets")
    assert_no_patient_leakage(records)
    summary = {
        split: {
            "patients": len({(r["source"], r["patient_id"]) for r in records if r["split"] == split}),
            "rois": sum(r["split"] == split for r in records),
            "rois_with_stone": sum(r["split"] == split and r["has_stone"] for r in records),
            "by_source": dict(Counter(r["source"] for r in records if r["split"] == split)),
        }
        for split in SPLITS
    }
    if not check_only:
        manifest = {
            "dataset": "combined",
            "description": "Chinese (preprocessed_roi_sdt) + Barlicki (06_zbior_koncowy/main); split = union of the "
                           "original patient-level splits (70/15/15, stratified by stone size); files are hard links",
            "sources": sources,
            "target_spacing_mm": spacing,
            "split_summary": summary,
            "roi_count": len(records),
            "rois": records,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"actions": dict(actions), "summary": summary}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=OUT)
    p.add_argument("--check", action="store_true", help="only verify an existing build")
    a = p.parse_args(argv)
    out = ROOT / a.out
    missing = [rel for rel in SOURCES.values() if not (ROOT / rel).exists()]
    if missing:
        print(f"Brak manifestów: {missing} - najpierw skopiuj dane (INSTRUKCJA_DANYCH.txt)")
        return 1
    result = build(ROOT, out, SOURCES, check_only=a.check)
    for split, s in result["summary"].items():
        print(f"{split:5s}: {s['patients']:3d} pacjentów, {s['rois']:3d} ROI ({s['rois_with_stone']} z kamieniem) {s['by_source']}")
    print("pliki:", result["actions"])
    if a.check and result["actions"].get("MISSING"):
        print("Brakuje plików - uruchom bez --check")
        return 1
    print(f"OK -> {out / 'manifest.json'}" if not a.check else "OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
