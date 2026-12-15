"""Patient-level splits of the Barlicki dataset (two schemes) -> ``patient_splits.json``.

Scheme ``main``: train / val / test = 70 / 15 / 15 %, stratified by the size
class of the largest stone (Excel column ``Przedział wielkości``) x CT scanner
model, the same allocation method as ``tools/split_chinese.py``.

Scheme ``scanner_lightspeed``: robustness to a different scanner. Train / val
(85 / 15 %, stratified the same way) only from Revolution CT and Optima CT540;
test = all LightSpeed VCT patients (an older scanner generation, 2010-2018).

Patient groups (the same in both schemes):

* excluded (``EXCLUDED_PATIENTS``) – in no split at all, listed with the reason,
* ``test_extra`` – never used for training: native series only 5 mm thick, or
  only a sharp lung kernel; may be evaluated separately,
* uncertain report ("stone or calcification") – forced into ``test`` in
  ``main``; in ``scanner_lightspeed`` they are in ``test`` if scanned on the
  LightSpeed, otherwise in ``held_out`` (not used).

The size class from the Excel export is used because stone masks do not exist
yet; it can be replaced by the mask volume (as in the Chinese split) later.
Each patient entry carries the image path relative to the manifest. Output:
``datasets/barlicki/podzial_wstepny/patient_splits.json`` (provisional: the
final split is made from the stone masks, PLAN.md step 6).
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import barlicki_paths as paths  # noqa: E402
from preprocessing.dataset_paths import portable_path  # noqa: E402
from tools.split_chinese import _largest_remainder_counts  # noqa: E402

DEFAULT_TABLE = paths.PATIENT_TABLE
DEFAULT_RAS_MANIFEST = paths.RAS_MANIFEST
DEFAULT_OUTPUT = paths.SPLITS
SIZE_CLASSES = ("<5 mm", "5–9 mm", "10–19 mm", "≥20 mm lub odlewowa")
SIZE_KEYS = {"<5 mm": "lt5", "5–9 mm": "5_9", "10–19 mm": "10_19", "≥20 mm lub odlewowa": "ge20_or_staghorn"}
SCANNERS = ("Revolution CT", "Optima CT540", "LightSpeed VCT")
TEST_SCANNER = "LightSpeed VCT"

# Excluded from every split; source files are kept (as wd0218_ps in the Chinese set).
EXCLUDED_PATIENTS = {
    134: "wybrana seria natywna (STD-1.25, filtr LUNG) obejmuje tylko klatkę piersiową – nerek nie ma w "
         "obrazie, TotalSegmentator nie znalazł nerek (decyzja 2026-12-11)",
}

# Report does not settle whether the bright focus in the kidney is a stone or a
# calcification (checked by hand on the report sentences, 2026-12-10).
UNCERTAIN_PATIENTS = {
    12: "złóg lub zwapnienie w naczyniu (3 mm, NL)",
    27: "liczne bardzo drobne złogi lub zwapnienia w rzucie piramid",
    35: "złogi i zwapnienia w tej samej nerce",
    47: "możliwy słabo uwapniony złóg 7 mm",
    61: "duży złóg z poprzedniego badania obecnie niewidoczny",
    64: "zwapnienie 5 mm – możliwy złóg",
    109: "marskie nerki ze zwapnieniami, złogami i uwapnionymi torbielami",
    144: "zwapnienie lub złóg 13x4 mm",
    152: "drobne słabo uwapnione złogi / zwapnienia do 3 mm",
    163: "obszar nieregularnych zwapnień 15 mm – najprawdopodobniej złogi",
    175: "zwapnienie / złóg 3 mm",
}


def patient_number(patient_id: str) -> int:
    return int(patient_id.rsplit("_", 1)[-1])


def scanner_name(model: str) -> str:
    for name in SCANNERS:
        if name.lower() in str(model).lower():
            return name
    raise ValueError(f"Unknown scanner model: {model!r}")


def load_patients(table: Path, ras_manifest: Path, output: Path) -> list[dict[str, Any]]:
    rows = pd.read_excel(table, sheet_name="Pacjenci")
    ras = json.loads(ras_manifest.read_text(encoding="utf-8"))
    images = {p["patient_id"]: p for p in ras["patients"]}
    patients = []
    for _, r in rows.iterrows():
        pid = r["Pacjent"]
        if patient_number(pid) in EXCLUDED_PATIENTS:
            continue
        if pid not in images:
            raise ValueError(f"{pid}: no RAS volume in {ras_manifest}")
        if r["Przedział wielkości"] not in SIZE_CLASSES:
            raise ValueError(f"{pid}: unknown size class {r['Przedział wielkości']!r}")
        image = (ras_manifest.parent / images[pid]["image"]).resolve()
        thick = float(r["Grubość warstwy mm"])
        kernel = str(r["Kernel"])
        extra = []
        if thick > 3:
            extra.append(f"seria natywna tylko {thick:g} mm")
        if kernel.upper() in {"LUNG", "BONE", "BONEPLUS", "CHST"}:
            extra.append(f"tylko ostry filtr {kernel}")
        n = patient_number(pid)
        patients.append({
            "patient_id": pid,
            "image": portable_path(image, output.parent),
            "scanner": scanner_name(r["Model aparatu"]),
            "size_class": SIZE_KEYS[r["Przedział wielkości"]],
            "size_class_label": r["Przedział wielkości"],
            "largest_stone_mm_excel": None if pd.isna(r["Największy złóg mm"]) else float(r["Największy złóg mm"]),
            "slice_spacing_mm": float(r["Odstęp między warstwami mm"]),
            "kernel": kernel,
            "contrast_exam": r["Kontrast w badaniu (RIS)"] == "z kontrastem",
            "list": r["Lista"],
            "test_extra_reason": "; ".join(extra) or None,
            "uncertain_reason": UNCERTAIN_PATIENTS.get(n),
        })
    unknown = set(UNCERTAIN_PATIENTS) - {patient_number(p["patient_id"]) for p in patients}
    if unknown:
        raise ValueError(f"Uncertain patients not in the table: {sorted(unknown)}")
    return patients


def allocate(patients: list[dict[str, Any]], names: tuple[str, ...], ratios: tuple[float, ...],
             forced: dict[str, str], seed: int) -> dict[str, list[dict[str, Any]]]:
    """Stratified allocation (size class x scanner) with some patients forced into a split.

    Split totals come from the largest remainder rule over all patients; then,
    as in ``split_chinese._allocation_matrix``, one patient at a time goes to the
    stratum / split cell that is furthest below its ideal count. Forced
    patients occupy their cells first.
    """
    totals = _largest_remainder_counts(len(patients), ratios)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for p in patients:
        strata.setdefault((p["size_class"], p["scanner"]), []).append(p)
    keys = sorted(strata)
    rng = random.Random(seed)
    matrix = {k: [0] * len(names) for k in keys}
    pools = {}
    for k in keys:
        group = sorted(strata[k], key=lambda p: p["patient_id"])
        rng.shuffle(group)
        for p in group:
            if p["patient_id"] in forced:
                matrix[k][names.index(forced[p["patient_id"]])] += 1
        pools[k] = [p for p in group if p["patient_id"] not in forced]
    column_left = [totals[j] - sum(matrix[k][j] for k in keys) for j in range(len(names))]
    if min(column_left) < 0:
        raise ValueError(f"Forced patients exceed split totals {dict(zip(names, totals))}")
    row_left = {k: len(pools[k]) for k in keys}
    ideals = {k: [len(strata[k]) * r for r in ratios] for k in keys}
    while sum(row_left.values()):
        cands = [(ideals[k][j] - matrix[k][j], -keys.index(k), -j, k, j)
                 for k in keys for j in range(len(names)) if row_left[k] and column_left[j]]
        if not cands:
            raise ValueError("Cannot satisfy split totals")
        *_, k, j = max(cands)
        matrix[k][j] += 1
        row_left[k] -= 1
        column_left[j] -= 1
    splits: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    for k in keys:
        forced_here = [p for p in strata[k] if p["patient_id"] in forced]
        for p in forced_here:
            splits[forced[p["patient_id"]]].append(p)
        free = pools[k]
        start = 0
        for j, n in enumerate(names):
            count = matrix[k][j] - sum(1 for p in forced_here if forced[p["patient_id"]] == n)
            splits[n].extend(free[start:start + count])
            start += count
    for n in names:
        splits[n].sort(key=lambda p: patient_number(p["patient_id"]))
    return splits


def entry(p: dict[str, Any], split: str, reason: str | None = None) -> dict[str, Any]:
    keep = ["patient_id", "image", "scanner", "size_class", "size_class_label", "largest_stone_mm_excel",
            "slice_spacing_mm", "kernel", "contrast_exam", "list"]
    e = {k: p[k] for k in keep}
    e["split"] = split
    if p["uncertain_reason"]:
        e["uncertain"] = p["uncertain_reason"]
    if reason:
        e["reason"] = reason
    return e


def summary_table(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out = {}
    for name, items in splits.items():
        out[name] = {
            "patients": len(items),
            "size_class": dict(Counter(p["size_class"] for p in items)),
            "scanner": dict(Counter(p["scanner"] for p in items)),
            "uncertain": sum(1 for p in items if p.get("uncertain") or p.get("uncertain_reason")),
        }
    return out


def build(patients: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    extra = [p for p in patients if p["test_extra_reason"]]
    usable = [p for p in patients if not p["test_extra_reason"]]

    # (a) main
    forced = {p["patient_id"]: "test" for p in usable if p["uncertain_reason"]}
    main = allocate(usable, ("train", "val", "test"), (0.70, 0.15, 0.15), forced, seed)
    main_splits = {n: [entry(p, n) for p in items] for n, items in main.items()}
    main_splits["test_extra"] = [entry(p, "test_extra", p["test_extra_reason"]) for p in extra]

    # (b) scanner held out
    trainable = [p for p in usable if p["scanner"] != TEST_SCANNER and not p["uncertain_reason"]]
    held = [p for p in usable if p["scanner"] != TEST_SCANNER and p["uncertain_reason"]]
    tv = allocate(trainable, ("train", "val"), (0.85, 0.15), {}, seed)
    scanner_splits = {n: [entry(p, n) for p in items] for n, items in tv.items()}
    scanner_splits["test"] = [entry(p, "test") for p in usable if p["scanner"] == TEST_SCANNER]
    scanner_splits["test_extra"] = [entry(p, "test_extra", p["test_extra_reason"]) for p in extra]
    scanner_splits["held_out"] = [entry(p, "held_out", "niepewny opis – poza treningiem, inny aparat niż testowy")
                                  for p in held]
    for s in scanner_splits.values():
        s.sort(key=lambda p: patient_number(p["patient_id"]))

    def check(splits):
        ids = [p["patient_id"] for items in splits.values() for p in items]
        if len(ids) != len(set(ids)) or len(ids) != len(patients):
            raise ValueError("Splits are not a partition of all patients")
    check(main_splits)
    check(scanner_splits)
    return {
        "dataset": "barlicki",
        "seed": seed,
        "patients": len(patients),
        "excluded_patients": [{"patient_id": f"Kamica_nerkowa_{n}", "reason": reason}
                              for n, reason in sorted(EXCLUDED_PATIENTS.items())],
        "stratification": "size class of the largest stone (Excel 'Przedział wielkości') x scanner model",
        "patient_level": True,
        "schemes": {
            "main": {
                "description": "70/15/15; uncertain reports forced into test; test_extra never used for training",
                "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
                "summary": summary_table(main_splits),
                "splits": main_splits,
            },
            "scanner_lightspeed": {
                "description": f"train/val 85/15 on {SCANNERS[0]} + {SCANNERS[1]}; test = all {TEST_SCANNER}",
                "ratios": {"train": 0.85, "val": 0.15},
                "test_scanner": TEST_SCANNER,
                "summary": summary_table(scanner_splits),
                "splits": scanner_splits,
            },
        },
    }


def print_summary(result: dict[str, Any]) -> None:
    for name, scheme in result["schemes"].items():
        print(f"\n== {name}: {scheme['description']}")
        rows = []
        for split, s in scheme["summary"].items():
            rows.append({"split": split, "pacjenci": s["patients"],
                         **{k: s["size_class"].get(k, 0) for k in SIZE_KEYS.values()},
                         **{k: s["scanner"].get(k, 0) for k in SCANNERS}, "niepewni": s["uncertain"]})
        print(pd.DataFrame(rows).to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--ras-manifest", type=Path, default=DEFAULT_RAS_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        patients = load_patients(args.table, args.ras_manifest, args.output)
        result = build(patients, args.seed)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(result)
    print(f"\nSaved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
