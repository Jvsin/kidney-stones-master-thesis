"""Build the ICZMP patient list (test-only) with duplicates merged.

Reads ``preprocessed_ras/manifest.json`` and writes:

* ``patients.json`` – included patients (all in split ``test``), excluded
  duplicates, and stone slices as RAS z indices. It holds no report text, so it
  can be committed.
* ``descriptions.md`` – full ``info.txt`` texts per patient, with the texts of
  merged duplicates and slice numbers translated to RAS z indices. It contains
  radiology reports and is ignored by Git.
"""

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW_DIRNAME = "original_dicoms"  # raw PacN folders with DICOM and info.txt

# Same acquisition exported twice (pixel-identical series, checked with
# tools/view_dicom.py and series_fingerprints): excluded -> kept.
DUPLICATES = {
    "Pac1": "Pac3",
    "Pac17": "Pac7",
    "Pac9": "Pac14",
}

# Slice ranges written in info.txt, transcribed by hand. "uncertain" marks
# notes with "???" (possible phlebolith / vascular calcification).
# The numbering differs between notes (checked against kidney/bladder masks
# from TotalSegmentator and against stones_slices of the duplicate Pac7):
#   "instance"    - DICOM InstanceNumber, head to feet (Pac17 notes),
#   "z_from_feet" - slice index from the feet end, i.e. the RAS z index
#                   (Pac15, Pac16, Pac18-Pac21; e.g. Pac16 "ureter orifice at
#                   the bladder" lands on the bladder only in this reading).
# Whether those viewers counted from 0 or 1 is unknown (+-1 slice).
SLICE_NOTES: dict[str, list[dict[str, Any]]] = {
    "Pac15": [{"slices": (80, 91), "status": "stone", "numbering": "z_from_feet"}],
    "Pac16": [{"slices": (107, 117), "status": "stone", "numbering": "z_from_feet"}],
    "Pac17": [
        {"slices": (394, 400), "status": "stone", "numbering": "instance"},
        {"slices": (118, 125), "status": "stone", "numbering": "instance"},
        {"slices": (125, 129), "status": "uncertain", "numbering": "instance"},
    ],
    "Pac18": [
        {"slices": (1147, 1165), "status": "stone", "numbering": "z_from_feet"},
        {"slices": (958, 966), "status": "stone", "numbering": "z_from_feet"},
        {"slices": (374, 392), "status": "uncertain", "numbering": "z_from_feet"},
    ],
    "Pac19": [{"slices": (472, 480), "status": "stone", "numbering": "z_from_feet"}],
    "Pac20": [
        {"slices": (357, 363), "status": "stone", "numbering": "z_from_feet"},
        {"slices": (385, 389), "status": "stone", "numbering": "z_from_feet"},
        {"slices": (408, 413), "status": "stone", "numbering": "z_from_feet"},
    ],
    "Pac21": [
        {"slices": (812, 824), "status": "stone", "numbering": "z_from_feet"},
        {"slices": (841, 856), "status": "stone", "numbering": "z_from_feet"},
        {"slices": (916, 926), "status": "stone", "numbering": "z_from_feet"},
    ],
}

# Kept in the test set but reported separately as difficult cases.
HARD_EXAMPLES = {
    "Pac5": "Contrast-enhanced (urographic phase) child CT; fungal bezoar with "
            "calcifications in the right renal pelvis - tests robustness to contrast",
}

PENDING_DECISIONS = {
    "Pac12": "362 of 1431 slices are interpolated; decide when creating masks",
}


def to_ranges(values: list[int]) -> list[list[int]]:
    """[1, 2, 3, 7] -> [[1, 3], [7, 7]]."""
    ranges: list[list[int]] = []
    for value in sorted(set(values)):
        if ranges and value == ranges[-1][1] + 1:
            ranges[-1][1] = value
        else:
            ranges.append([value, value])
    return ranges


def bridge_interpolated(stone_z: list[int], interpolated: list[int]) -> list[int]:
    """Add interpolated slices lying in a gap between two stone slices.

    Missing DICOM files are missing from ``stones_slices`` too, so a gap made
    only of interpolated slices does not mean the stone disappears there.
    """
    filler = set(interpolated)
    result = set(stone_z)
    ordered = sorted(stone_z)
    for low, high in zip(ordered, ordered[1:]):
        gap = range(low + 1, high)
        if len(gap) and all(z in filler for z in gap):
            result.update(gap)
    return sorted(result)


def format_ranges(ranges: list[list[int]]) -> str:
    return ", ".join(f"{a}–{b}" if a != b else str(a) for a, b in ranges) or "–"


def instance_range_to_z(instances: tuple[int, int], z_to_instance: list[int | None]) -> list[int]:
    """Translate an InstanceNumber range to a sorted [z_low, z_high] range."""
    lookup = {instance: z for z, instance in enumerate(z_to_instance) if instance is not None}
    low, high = sorted(instances)
    missing = [n for n in (low, high) if n not in lookup]
    if missing:
        raise ValueError(f"InstanceNumber {missing} not in volume")
    return sorted([lookup[low], lookup[high]])


def note_to_z(note: dict[str, Any], z_to_instance: list[int | None]) -> list[int]:
    """RAS z range of a slice note, according to its numbering."""
    if note["numbering"] == "instance":
        # Duplicates share the same volume, so the source's own mapping applies.
        return instance_range_to_z(note["slices"], z_to_instance)
    if note["numbering"] == "z_from_feet":
        low, high = sorted(note["slices"])
        if low < 0 or high >= len(z_to_instance):
            raise ValueError(f"Slice range {low}-{high} outside volume of {len(z_to_instance)} slices")
        return [low, high]
    raise ValueError(f"Unknown numbering: {note['numbering']}")


def read_info(patient_dir: Path) -> str | None:
    files = sorted(patient_dir.glob("in*.txt"))
    if not files:
        return None
    raw = files[0].read_bytes()
    for encoding in ("utf-8-sig", "cp1250"):
        try:
            return raw.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {files[0]}")


def patient_record(ras: dict[str, Any], merged: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine one kept patient with the duplicates merged into it."""
    stone_sources: dict[str, list[int]] = {}
    notes = []
    for source in [ras, *merged]:
        z_values = [s["z_index"] for s in source["stone_slices"] if s["z_index"] is not None]
        if z_values:
            stone_sources[source["patient_id"]] = z_values
        for note in SLICE_NOTES.get(source["patient_id"], []):
            z_range = note_to_z(note, source["z_index_to_instance_number"])
            notes.append(
                {
                    "source": source["patient_id"],
                    "info_range": list(note["slices"]),
                    "numbering": note["numbering"],
                    "z_range": z_range,
                    "status": note["status"],
                }
            )
    acquired_stone_z = sorted({z for values in stone_sources.values() for z in values})
    all_stone_z = bridge_interpolated(acquired_stone_z, ras["interpolated_slices"])
    record = {
        "patient_id": ras["patient_id"],
        "image": ras["image"],
        "split": "test",
        "shape": ras["shape"],
        "spacing_mm": ras["spacing_mm"],
        "series_description": ras["series_description"],
        "merged_duplicates": [m["patient_id"] for m in merged],
        "stone_slices_z": to_ranges(all_stone_z),
        "stone_slices_z_by_source": {k: to_ranges(v) for k, v in stone_sources.items()},
        "stone_slices_z_interpolated_added": len(all_stone_z) - len(acquired_stone_z),
        "slice_notes": notes,
        "interpolated_slices": len(ras["interpolated_slices"]),
        "has_slice_annotation": bool(all_stone_z or notes),
        "stone_mask": None,
    }
    if ras["patient_id"] in HARD_EXAMPLES:
        record["hard_example"] = HARD_EXAMPLES[ras["patient_id"]]
    if ras["patient_id"] in PENDING_DECISIONS:
        record["pending_decision"] = PENDING_DECISIONS[ras["patient_id"]]
    return record


def build(source: Path) -> tuple[dict[str, Any], str]:
    if not (source / RAW_DIRNAME).is_dir():
        raise ValueError(f"Raw patient folders not found: {source / RAW_DIRNAME}")
    manifest = json.loads((source / "preprocessed_ras" / "manifest.json").read_text(encoding="utf-8"))
    ras = {p["patient_id"]: p for p in manifest["patients"]}

    for excluded, kept in DUPLICATES.items():
        if excluded not in ras or kept not in ras:
            raise ValueError(f"Duplicate pair not in RAS manifest: {excluded} -> {kept}")
        shared = set(ras[excluded]["series_fingerprints"].values()) & set(ras[kept]["series_fingerprints"].values())
        if not shared:
            raise ValueError(f"{excluded} and {kept} share no DICOM series (not the same acquisition)")

    patients = []
    descriptions = [
        "# ICZMP – opisy pacjentów\n",
        "Plik lokalny (ignorowany przez Git): zawiera opisy badań z `info.txt`.\n",
        "Indeksy z w RAS: 0 = stopy. Numery w opisach to `InstanceNumber` (od głowy).\n",
        f"Wykluczone duplikaty: {', '.join(f'{e} → {k}' for e, k in DUPLICATES.items())}.\n",
    ]
    for patient_id in sorted(ras, key=lambda p: int(p[3:])):
        if patient_id in DUPLICATES:
            continue
        merged = [ras[e] for e, k in DUPLICATES.items() if k == patient_id]
        record = patient_record(ras[patient_id], merged)
        patients.append(record)

        lines = [f"\n---\n\n## {patient_id}\n"]
        if merged:
            lines.append(f"Scalono z: **{', '.join(record['merged_duplicates'])}** (identyczne obrazy).\n")
        lines.append(f"- seria: {record['series_description']}, kształt {record['shape']}")
        lines.append(f"- slice'y z kamieniem (`stones_slices`, z): {format_ranges(record['stone_slices_z'])}")
        if record["stone_slices_z_interpolated_added"]:
            lines.append(
                f"  - w tym {record['stone_slices_z_interpolated_added']} interpolowanych slice'ów "
                "wypełniających luki między oznaczonymi"
            )
        for src, ranges in record["stone_slices_z_by_source"].items():
            if len(record["stone_slices_z_by_source"]) > 1:
                lines.append(f"  - z {src}: {format_ranges(ranges)}")
        for note in record["slice_notes"]:
            a, b = note["info_range"]
            numbering = "InstanceNumber" if note["numbering"] == "instance" else "slice od stóp"
            lines.append(
                f"- notatka {note['source']}: {numbering} {a}–{b} → z {note['z_range'][0]}–{note['z_range'][1]}"
                + (" (niepewne)" if note["status"] == "uncertain" else "")
            )
        if record["interpolated_slices"]:
            lines.append(f"- interpolowane slice'y: {record['interpolated_slices']}")
        if "hard_example" in record:
            lines.append(f"- **hard example:** {record['hard_example']}")
        if "pending_decision" in record:
            lines.append(f"- **do decyzji:** {record['pending_decision']}")
        if not record["has_slice_annotation"]:
            lines.append("- brak oznaczonych slice'ów – kamienie trzeba znaleźć na podstawie opisu")
        for source_id in [patient_id, *record["merged_duplicates"]]:
            text = read_info(source / RAW_DIRNAME / source_id)
            lines.append(f"\n### Opis z {source_id}/info.txt\n")
            lines.append("```text\n" + (text or "(brak pliku)") + "\n```")
        descriptions.append("\n".join(lines) + "\n")

    result = {
        "dataset": str(source.resolve()),
        "ras_manifest": "preprocessed_ras/manifest.json",
        "purpose": "test only (evaluation of models trained on other datasets)",
        "slice_index_convention": "RAS z index, 0 = feet; ranges are inclusive [low, high]",
        "excluded_patients": [
            {"patient_id": e, "reason": f"Pixel-identical duplicate of {k}", "duplicate_of": k}
            for e, k in DUPLICATES.items()
        ],
        "summary": {
            "test": {
                "patients": len(patients),
                "with_slice_annotation": sum(p["has_slice_annotation"] for p in patients),
                "without_slice_annotation": [p["patient_id"] for p in patients if not p["has_slice_annotation"]],
                "pending_decisions": list(PENDING_DECISIONS),
                "hard_examples": list(HARD_EXAMPLES),
            }
        },
        "splits": {"test": patients},
    }
    return result, "\n".join(descriptions)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "datasets" / "iczmp")
    args = parser.parse_args()
    try:
        result, descriptions = build(args.source)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    (args.source / "patients.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.source / "descriptions.md").write_text(descriptions, encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved: {args.source / 'patients.json'}")
    print(f"Saved: {args.source / 'descriptions.md'} (local only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
