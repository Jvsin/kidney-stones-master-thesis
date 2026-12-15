"""Final Barlicki dataset (PLAN.md steps 6-7): patient split from the stone masks and export.

Input: ``05_maski_kamieni/`` (397 ROIs with hand-drawn stone masks, review state,
``decyzje_walidacji.json``), the untouched kidney-only masks of
``04_wycinanie_roi_nerek/`` (to restore the kidney label under removed specks)
and the patient table / RAS manifest used by ``tools/split_barlicki.py``.

Rules applied to every ROI (``export_rules`` in each manifest):

* every ROI must be reviewed (no ``pending``);
* validation decision (``decyzje_walidacji.json``; ROIs without an entry:
  ``edited`` -> TRENING, ``approved`` -> TRENING (negatyw)):
  WYKLUCZ -> the kidney is left out of every split (listed in ``excluded_rois``);
  TRENING (słaby) -> kept with ``weak: true``;
* stone components (26-connectivity) of at most ``MAX_SPECK_VOXELS`` voxels are
  removed (kidney label restored from 04); when they were the only stone of a
  kidney marked as containing one, the kidney is excluded instead of becoming
  a false negative;
* patients with no kidney left are not split.

Split (patient level, seed 42): stratified by the size class of the largest
stone in the final masks (``none`` / ``small`` / ``medium`` / ``large``, the
thresholds of the Chinese split: 28 and 315 mm3) x scanner, with the
allocation of ``tools/split_barlicki.py``. Patients with uncertain reports go
back to normal stratification (their doubtful kidneys were settled or excluded
during the validation); ``uncertain_report`` stays in their records.

Output (``06_zbior_koncowy/``, a snapshot: files are copied, never linked to 05)::

    patient_splits.json            both schemes, per patient: split, size class, kidneys
    main/                          70/15/15: manifest.json + train/ val/ test/
    scanner_lightspeed/            train/val 85/15 on Revolution CT + Optima CT540, test = LightSpeed VCT
                                   (files hard-linked to main/ when possible - same bytes, no extra space)
    test_extra/                    5 mm series, never trained on: manifest.json + test/
    eksport_raport.csv, README.md

Each manifest follows the Chinese format (``src/data/preprocessing.load_manifest``).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import barlicki_paths as paths  # noqa: E402
from tools import split_barlicki as sb  # noqa: E402
from tools.split_chinese import MEDIUM_MAX_MM3, SMALL_MAX_MM3  # noqa: E402

STONE, KIDNEY = 1, 2
MAX_SPECK_VOXELS = 3
SPACING_XYZ = (0.75, 0.75, 1.25)
VOXEL_MM3 = float(np.prod(SPACING_XYZ))
STRUCTURE = np.ones((3, 3, 3), dtype=bool)
SEED = 42
KEEP = {"TRENING": "stone", "TRENING (słaby)": "weak", "TRENING (negatyw)": "negative"}
SCHEMES = ("main", "scanner_lightspeed")
SIZE_LABELS = {
    "none": "brak kamienia w ROI",
    "small": f"≤ {SMALL_MAX_MM3:g} mm³",
    "medium": f"{SMALL_MAX_MM3:g}–{MEDIUM_MAX_MM3:g} mm³",
    "large": f"> {MEDIUM_MAX_MM3:g} mm³",
}


def size_class(mm3: float) -> str:
    if mm3 <= 0:
        return "none"
    if mm3 <= SMALL_MAX_MM3:
        return "small"
    return "medium" if mm3 <= MEDIUM_MAX_MM3 else "large"


def roi_key(roi: dict[str, Any]) -> str:
    return f"{roi['split']}/{roi['patient_id']}_{roi['side']}"


def clean_mask(mask: np.ndarray, kidney_ref: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove stone specks of <= MAX_SPECK_VOXELS voxels; restore the kidney label there from ``kidney_ref``."""
    labels, count = ndimage.label(mask == STONE, structure=STRUCTURE)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    specks = [i + 1 for i, s in enumerate(sizes) if s <= MAX_SPECK_VOXELS]
    out = mask.copy()
    if specks:
        removed = np.isin(labels, specks)
        out[removed] = kidney_ref[removed]
    kept = sorted((int(s) for s in sizes if s > MAX_SPECK_VOXELS), reverse=True)
    if not set(np.unique(out).tolist()) <= {0, STONE, KIDNEY}:
        raise ValueError("labels outside {0, 1, 2}")
    if not np.array_equal(out == KIDNEY, (kidney_ref == KIDNEY) & (out != STONE)):
        raise ValueError("kidney label differs from the 04 kidney mask")
    return out, {
        "drawn_components": int(count),
        "removed_specks": len(specks),
        "removed_speck_voxels": int(sum(sizes[i - 1] for i in specks)),
        "stone_components": len(kept),
        "stone_voxels_in_roi": int(sum(kept)),
        "largest_stone_mm3": round(kept[0] * VOXEL_MM3, 3) if kept else 0.0,
    }


def load_rois(masks: Path, kidney_ref: Path, decisions_path: Path) -> tuple[list[dict], dict]:
    """Every ROI of 05 with its decision and cleaned-mask statistics (masks are not kept in memory)."""
    manifest = json.loads((masks / "manifest.json").read_text(encoding="utf-8"))
    state = json.loads((masks / "manual_review_state.json").read_text(encoding="utf-8"))["rois"]
    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))["rois"]
    unknown = set(decisions) - {roi_key(r) for r in manifest["rois"]}
    if unknown:
        raise ValueError(f"Decisions for unknown ROIs: {sorted(unknown)}")
    rois = []
    for roi in manifest["rois"]:
        key = roi_key(roi)
        status = state.get(key, {}).get("status", "pending")
        if status == "pending":
            raise ValueError(f"{key}: not reviewed")
        mask = np.load(masks / roi["mask_npy"])
        drawn = bool((mask == STONE).any())
        if key in decisions:
            decision = decisions[key]["decyzja"]
            reason = decisions[key].get("uzasadnienie", "")
        elif status == "flagged":
            raise ValueError(f"{key}: flagged without a validation decision")
        else:
            decision = "TRENING" if drawn else "TRENING (negatyw)"
            reason = ""
        if decision not in KEEP and decision != "WYKLUCZ":
            raise ValueError(f"{key}: unknown decision {decision!r}")
        _, stats = clean_mask(mask, np.load(kidney_ref / roi["mask_npy"]))
        record = {**roi, "key": key, "review_status": status, "note": state.get(key, {}).get("note", ""),
                  "decision": decision, "decision_reason": reason, **stats}
        if decision == "TRENING (negatyw)" and drawn:
            raise ValueError(f"{key}: decision 'negatyw' but the mask has a stone")
        if decision == "WYKLUCZ":
            record["exclusion"] = "walidacja: " + reason
        elif decision != "TRENING (negatyw)" and drawn and not stats["stone_components"]:
            record["exclusion"] = (f"automatycznie: jedyne zaznaczenie ma ≤ {MAX_SPECK_VOXELS} woksele "
                                   "(pusta maska byłaby fałszywym negatywem)")
        elif decision != "TRENING (negatyw)" and not drawn:
            raise ValueError(f"{key}: decision {decision!r} but the mask is empty")
        rois.append(record)
    return rois, manifest


def attach_patients(rois: list[dict], output: Path) -> tuple[list[dict], list[dict]]:
    """Patients of ``split_barlicki`` with the size class from the final masks; drops patients with no kidney left."""
    by_patient: dict[str, list[dict]] = {}
    for r in rois:
        by_patient.setdefault(r["patient_id"], []).append(r)
    patients, dropped = [], []
    for p in sb.load_patients(paths.PATIENT_TABLE, paths.RAS_MANIFEST, output):
        kept = [r for r in by_patient.get(p["patient_id"], []) if "exclusion" not in r]
        if not kept:
            dropped.append({"patient_id": p["patient_id"],
                            "reason": "wszystkie nerki wykluczone po walidacji masek"})
            continue
        largest = max(r["largest_stone_mm3"] for r in kept)
        stone_sides = sorted(r["side"] for r in kept if r["stone_components"])
        cls = size_class(largest)
        p.update(size_class=cls, size_class_label=SIZE_LABELS[cls], largest_stone_mm3=largest,
                 stone_sides="".join(stone_sides), kidneys=sorted(kept, key=lambda r: r["side"]))
        patients.append(p)
    return patients, dropped


def patient_entry(p: dict[str, Any], split: str, reason: str | None = None) -> dict[str, Any]:
    e = sb.entry(p, split, reason)
    e.pop("uncertain", None)
    if p["uncertain_reason"]:
        e["uncertain_report"] = p["uncertain_reason"]
    e.update(largest_stone_mm3=p["largest_stone_mm3"], stone_sides=p["stone_sides"],
             kidneys={r["side"]: {"decision": r["decision"], "stone_components": r["stone_components"],
                                  "largest_stone_mm3": r["largest_stone_mm3"]} for r in p["kidneys"]})
    return e


def build_splits(patients: list[dict], seed: int) -> dict[str, dict[str, list[dict]]]:
    extra = [p for p in patients if p["test_extra_reason"]]
    usable = [p for p in patients if not p["test_extra_reason"]]
    main = sb.allocate(usable, ("train", "val", "test"), (0.70, 0.15, 0.15), {}, seed)
    trainable = [p for p in usable if p["scanner"] != sb.TEST_SCANNER]
    scanner = sb.allocate(trainable, ("train", "val"), (0.85, 0.15), {}, seed)
    scanner["test"] = sorted((p for p in usable if p["scanner"] == sb.TEST_SCANNER),
                             key=lambda p: sb.patient_number(p["patient_id"]))
    result = {}
    for name, splits in (("main", main), ("scanner_lightspeed", scanner)):
        result[name] = {split: [patient_entry(p, split) for p in items] for split, items in splits.items()}
        result[name]["test_extra"] = [patient_entry(p, "test_extra", p["test_extra_reason"]) for p in extra]
        ids = [e["patient_id"] for items in result[name].values() for e in items]
        if len(ids) != len(set(ids)) or len(ids) != len(patients):
            raise ValueError(f"{name}: splits are not a partition of the patients")
    return result


def split_summary(splits: dict[str, list[dict]]) -> dict[str, Any]:
    out = {}
    for name, items in splits.items():
        kidneys = [k for e in items for k in e["kidneys"].values()]
        out[name] = {
            "patients": len(items),
            "rois": len(kidneys),
            "rois_with_stone": sum(1 for k in kidneys if k["stone_components"]),
            "rois_without_stone": sum(1 for k in kidneys if not k["stone_components"]),
            "rois_weak": sum(1 for k in kidneys if k["decision"] == "TRENING (słaby)"),
            "stones": sum(k["stone_components"] for k in kidneys),
            "size_class": dict(Counter(e["size_class"] for e in items)),
            "scanner": dict(Counter(e["scanner"] for e in items)),
            "bilateral": sum(1 for e in items if len(e["stone_sides"]) == 2),
            "uncertain_report": sum(1 for e in items if e.get("uncertain_report")),
        }
    return out


def place(src: Path, dst: Path, link_from: Path | None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link_from is not None:
        try:
            os.link(link_from, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def roi_record(r: dict[str, Any], split: str, patient: dict[str, Any]) -> dict[str, Any]:
    stem = f"{r['patient_id']}_{r['side']}"
    rec = {
        "split": split, "patient_id": r["patient_id"], "side": r["side"],
        "image_npy": f"{split}/{stem}_img.npy", "mask_npy": f"{split}/{stem}_mask.npy",
        "roi_shape": r["roi_shape"], "has_stone": bool(r["stone_components"]),
        "stone_voxels_in_roi": r["stone_voxels_in_roi"], "stone_components": r["stone_components"],
        "largest_stone_mm3": r["largest_stone_mm3"], "weak": r["decision"] == "TRENING (słaby)",
        "decision": r["decision"], "removed_specks": r["removed_specks"],
        "scanner": patient["scanner"], "slice_spacing_mm": patient["slice_spacing_mm"], "kernel": patient["kernel"],
        "patient_size_class": patient["size_class"],
    }
    for k in ("kidney_ml", "roi_clipped_axes", "source_spacing_mm", "roi_start_resampled", "stones_outside_kidney_rois"):
        if k in r:
            rec[k] = r[k]
    if patient.get("uncertain_reason"):
        rec["uncertain_report"] = patient["uncertain_reason"]
    return rec


def export(rois: list[dict], source_manifest: dict, splits_json: dict, patients: list[dict], out: Path,
           masks: Path, kidney_ref: Path) -> dict[str, dict]:
    by_id = {p["patient_id"]: p for p in patients}
    excluded = [{"patient_id": r["patient_id"], "side": r["side"], "reason": r["exclusion"]}
                for r in rois if "exclusion" in r]
    common = {
        "dataset": "barlicki",
        "created": dt.date.today().isoformat(),
        "source": "../../05_maski_kamieni (kopia – zmiany w 05 nie wpływają na ten zbiór)",
        "patient_splits": "../patient_splits.json",
        "target_spacing_mm": source_manifest["target_spacing_mm"],
        "margin_voxels": source_manifest["margin_voxels"],
        "minimum_component_volume_mm3": source_manifest.get("minimum_component_volume_mm3"),
        "mask_resampling_mode": source_manifest.get("mask_resampling_mode"),
        "sdt_distance_space": source_manifest.get("sdt_distance_space"),
        "array_axes": source_manifest.get("array_axes"),
        "labels": {"0": "tło", "1": "kamień", "2": "nerka (TotalSegmentator)"},
        "export_rules": {
            "stone_connectivity": 26,
            "removed_specks_max_voxels": MAX_SPECK_VOXELS,
            "weak": "TRENING (słaby): złóg potwierdzony opisem, słaby w obrazie – raportować wyniki z nimi i bez nich",
            "excluded": "WYKLUCZ z walidacji albo jedyne zaznaczenie ≤ 3 wokseli",
        },
        "stones_outside_kidney_rois": source_manifest.get("stones_outside_kidney_rois", {}),
    }
    written: dict[str, dict] = {}
    main_files: dict[str, Path] = {}
    roots = {"main": out / "main", "scanner_lightspeed": out / "scanner_lightspeed", "test_extra": out / "test_extra"}
    jobs = [("main", s, e) for s, items in splits_json["main"].items() if s != "test_extra" for e in items]
    jobs += [("test_extra", "test", e) for e in splits_json["main"]["test_extra"]]
    jobs += [("scanner_lightspeed", s, e) for s, items in splits_json["scanner_lightspeed"].items()
             if s != "test_extra" for e in items]
    records: dict[str, list[dict]] = {k: [] for k in roots}
    by_key = {(r["patient_id"], r["side"]): r for r in rois}
    for scheme, split, e in jobs:
        patient = by_id[e["patient_id"]]
        for side in sorted(e["kidneys"]):
            r = by_key[(e["patient_id"], side)]
            rec = roi_record(r, split, patient)
            root = roots[scheme]
            for kind in ("image_npy", "mask_npy"):
                dst = root / rec[kind]
                ident = f"{r['patient_id']}_{side}_{kind}"
                if scheme == "scanner_lightspeed":
                    place(main_files[ident], dst, main_files[ident])
                    continue
                if kind == "image_npy":
                    place(masks / r["image_npy"], dst, None)
                else:
                    cleaned, stats = clean_mask(np.load(masks / r["mask_npy"]), np.load(kidney_ref / r["mask_npy"]))
                    if stats["stone_voxels_in_roi"] != r["stone_voxels_in_roi"]:
                        raise ValueError(f"{ident}: cleaning is not deterministic")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    np.save(dst, cleaned)
                main_files[ident] = dst
            records[scheme].append(rec)
    for scheme, root in roots.items():
        manifest = {**common, "scheme": scheme,
                    "description": {"main": "70/15/15, stratyfikacja: klasa wielkości największego kamienia × tomograf",
                                    "scanner_lightspeed": "train/val 85/15 na Revolution CT + Optima CT540; "
                                                          "test = wszyscy pacjenci z LightSpeed VCT",
                                    "test_extra": "seria natywna 5 mm – nigdy w treningu; split 'test' dla zgodności "
                                                  "z load_manifest"}[scheme],
                    "roi_count": len(records[scheme]),
                    "split_sizes": dict(Counter(r["split"] for r in records[scheme])),
                    "rois": records[scheme], "excluded_rois": excluded,
                    "excluded_patients": splits_json["excluded_patients"]}
        (root / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        written[scheme] = manifest
    return written


def write_report(rois: list[dict], splits_json: dict, path: Path) -> None:
    main_split = {e["patient_id"]: split for split, items in splits_json["schemes"]["main"]["splits"].items()
                  for e in items}
    scanner_split = {e["patient_id"]: split
                     for split, items in splits_json["schemes"]["scanner_lightspeed"]["splits"].items() for e in items}
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["roi", "split_main", "split_scanner", "review_status", "decision", "excluded", "stone_components",
                    "largest_stone_mm3", "stone_voxels", "removed_specks", "note"])
        for r in sorted(rois, key=lambda r: (sb.patient_number(r["patient_id"]), r["side"])):
            pid = r["patient_id"]
            w.writerow([f"{pid}_{r['side']}", main_split.get(pid, "–"), scanner_split.get(pid, "–"), r["review_status"],
                        r["decision"], r.get("exclusion", ""), r["stone_components"], r["largest_stone_mm3"],
                        r["stone_voxels_in_roi"], r["removed_specks"], r["note"]])


def problem_rows(rois: list[dict], splits_json: dict, masks: Path, kidney_ref: Path) -> tuple[list[str], list[str]]:
    """Markdown rows of the kept kidneys that needed a decision: weak ones and the other validated ones."""
    split_of = {scheme: {e["patient_id"]: split for split, items in splits_json["schemes"][scheme]["splits"].items()
                         for e in items} for scheme in SCHEMES}
    weak, other = [], []
    for r in sorted(rois, key=lambda r: (sb.patient_number(r["patient_id"]), r["side"])):
        if "exclusion" in r or not r["decision_reason"]:
            continue
        cleaned, _ = clean_mask(np.load(masks / r["mask_npy"]), np.load(kidney_ref / r["mask_npy"]))
        hu = np.load(masks / r["image_npy"], mmap_mode="r")[cleaned == STONE]
        stones = (f"{r['stone_components']} / {r['stone_voxels_in_roi']} / {int(hu.min())}–{int(hu.max())}"
                  if hu.size else "– (pusta)")
        why = r["decision_reason"].replace("|", "/")
        for prefix in ("Propozycja Claude, zaakceptowana 2026-12-14: ", "Twoja decyzja 2026-12-14: ",
                       "Twoja decyzja 2026-12-14. ", "Twoja decyzja; "):
            why = why.replace(prefix, "")
        row = (f"| {r['patient_id'].rsplit('_', 1)[1]} {r['side']} | {split_of['main'].get(r['patient_id'], '–')} | "
               f"{split_of['scanner_lightspeed'].get(r['patient_id'], '–')} | {r['decision']} | {stones} | "
               f"{(r['note'] or '–').replace('|', '/')} | {why} |")
        (weak if r["decision"] == "TRENING (słaby)" else other).append(row)
    return weak, other


def write_readme(splits_json: dict, rois: list[dict], path: Path, masks: Path = paths.STONE_MASKS,
                 kidney_ref: Path = paths.ROI) -> None:
    excluded = [r for r in rois if "exclusion" in r]
    auto = [r for r in excluded if r["exclusion"].startswith("automatycznie")]
    lines = [
        "# Etap 06 – zbiór końcowy Barlicki",
        "",
        "## Czego dotyczy",
        "Ostateczny podział pacjentów i zbiór `.npy` dla modeli (format jak `datasets/chinese/preprocessed_roi_sdt`).",
        "Wejście: `../05_maski_kamieni/` (maski kamieni po przeglądzie i walidacji, `decyzje_walidacji.json`).",
        "Zbiór jest **kopią** – późniejsze zmiany w 05 nie wpływają na 06 (żeby je przenieść, wygeneruj 06 ponownie).",
        "",
        "## Co zostało zrobione",
        f"- {splits_json['created']}: `python preprocessing\\export_barlicki_final.py` (seed {splits_json['seed']}).",
        f"- ROI w 05: {len(rois)}; wykluczone nerki: **{len(excluded)}** ({len(excluded) - len(auto)} z walidacji, "
        f"{len(auto)} automatycznie – jedyne zaznaczenie ≤ {MAX_SPECK_VOXELS} woksele: "
        f"{', '.join(r['patient_id'].rsplit('_', 1)[1] + ' ' + r['side'] for r in auto) or '–'}).",
        f"- Usunięte drobiny ≤ {MAX_SPECK_VOXELS} wokseli obok większych złogów: "
        f"{sum(r['removed_specks'] for r in rois if 'exclusion' not in r)} w "
        f"{sum(1 for r in rois if r['removed_specks'] and 'exclusion' not in r)} ROI.",
        f"- Pacjenci poza podziałem: " + ", ".join(f"{p['patient_id']} ({p['reason']})"
                                                  for p in splits_json["excluded_patients"]) + ".",
        "- Pacjenci z niepewnym opisem wrócili do zwykłej stratyfikacji (wątpliwe nerki rozstrzygnięte albo "
        "wykluczone w walidacji); w rekordach zostaje `uncertain_report`.",
        "",
        "## Zawartość",
        "| Folder | Opis |",
        "|---|---|",
        "| `main/` | 70/15/15, stratyfikacja: klasa wielkości największego kamienia (none / ≤ 28 / ≤ 315 / > 315 mm³) × tomograf |",
        "| `scanner_lightspeed/` | train/val 85/15 na Revolution CT + Optima CT540, test = wszyscy z LightSpeed VCT "
        "(pliki to twarde dowiązania do `main/` – te same bajty, bez dodatkowego miejsca) |",
        "| `test_extra/` | seria natywna 5 mm – nigdy w treningu (split `test` w manifeście) |",
        "| `patient_splits.json` | podział pacjentów w obu schematach + nerki i decyzje |",
        "| `eksport_raport.csv` | każde ROI: split, decyzja, wykluczenie, liczba kamieni, usunięte drobiny |",
        "",
        "Rekord ROI ma pola zbioru chińskiego (`split, patient_id, side, image_npy, mask_npy, roi_shape, has_stone, "
        "stone_voxels_in_roi`) oraz `weak` (złóg potwierdzony opisem, słaby w obrazie), `decision`, `scanner`, "
        "`stone_components`, `largest_stone_mm3`, `uncertain_report`. Wykluczone nerki: `excluded_rois`.",
        "",
    ]
    for scheme in SCHEMES:
        s = splits_json["schemes"][scheme]
        lines += [f"## Schemat `{scheme}`", "", s["description"], "",
                  "| Split | Pacjenci | ROI | ROI z kamieniem | w tym słabe | ROI bez kamienia | Kamienie | none | small "
                  "| medium | large | Revolution | Optima | LightSpeed | obustronne | niepewny opis |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for split, t in s["summary"].items():
            sc, sz = t["scanner"], t["size_class"]
            lines.append(f"| {split} | {t['patients']} | {t['rois']} | {t['rois_with_stone']} | {t['rois_weak']} | "
                         f"{t['rois_without_stone']} | "
                         f"{t['stones']} | " + " | ".join(str(sz.get(k, 0)) for k in SIZE_LABELS) + " | "
                         + " | ".join(str(sc.get(k, 0)) for k in sb.SCANNERS)
                         + f" | {t['bilateral']} | {t['uncertain_report']} |")
        lines.append("")
    lines += [
        "Kolumny: *ROI bez kamienia* – nerki z pustą maską kamienia (tylko nerka, etykieta 2; negatywy w treningu); "
        "*w tym słabe* – nerki z decyzją TRENING (słaby): złóg potwierdzony opisem, ale słabo widoczny w obrazie "
        "(mało wokseli / szczyt ok. 110–170 HU), pole `weak: true`; *none … large* – klasa wielkości największego "
        "kamienia pacjenta (none / ≤ 28 / ≤ 315 / > 315 mm³), liczona w pacjentach.",
        "",
        "Podgląd: `python tools\\view_final_barlicki.py` (opcje `--scheme`, `--split`, `--only stone|empty|weak`, np. `105L`).",
        "",
    ]
    weak, other = problem_rows(rois, splits_json, masks, kidney_ref)
    header = ["| ROI | main | scanner | Decyzja | Kamienie: składowe / woksele / HU | Notatka z przeglądu | Uzasadnienie |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"## Nerki problematyczne w zbiorze", "",
              f"### Słabe (`weak: true`) – {len(weak)}", "",
              "Złóg potwierdzony opisem (strona, miejsce, wielkość), ale ledwo widoczny w obrazie: mało wokseli i niski "
              "szczyt HU (małe albo słabo zwapniałe złogi, rozmyte w warstwach 2,5–5 mm). Zostają w treningu jako "
              "trudne przykłady; w ewaluacji raportować wyniki z nimi i bez nich.", "", *header, *weak, "",
              f"### Pozostałe nerki rozstrzygnięte w walidacji – {len(other)}", "",
              "Nerki, przy których w przeglądzie była wątpliwość (flaga albo notatka), a po walidacji zostały w zbiorze "
              "z pewną etykietą: złóg potwierdzony albo pewny negatyw (zwapnienia naczyń, torbiele – bez maski). "
              "Warto je pamiętać przy analizie błędów modelu (np. fałszywe alarmy na zwapnieniach).", "",
              *header, *other, ""]
    lines += ["## Wykluczone nerki", "", "| ROI | Powód |", "|---|---|"]
    lines += [f"| {r['patient_id'].rsplit('_', 1)[1]} {r['side']} | {r['exclusion']} |"
              for r in sorted(excluded, key=lambda r: (sb.patient_number(r["patient_id"]), r["side"]))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify(out: Path) -> list[str]:
    """Load every manifest with the training code, check files and build one sample of each dataset type."""
    from src.data.preprocessing import load_manifest, resolve_roi_paths

    lines = []
    for scheme in ("main", "scanner_lightspeed", "test_extra"):
        manifest_path = out / scheme / "manifest.json"
        manifest = load_manifest(manifest_path)
        for rec in manifest["rois"]:
            img_path, mask_path = resolve_roi_paths(rec, manifest_path.parent)
            img, mask = np.load(img_path, mmap_mode="r"), np.load(mask_path)
            if img.shape != mask.shape or list(img.shape) != list(rec["roi_shape"]):
                raise ValueError(f"{scheme}/{rec['image_npy']}: shape mismatch")
            if img.dtype != np.int16 or mask.dtype != np.uint8:
                raise ValueError(f"{scheme}/{rec['image_npy']}: dtype {img.dtype}/{mask.dtype}")
            if int((mask == STONE).sum()) != rec["stone_voxels_in_roi"]:
                raise ValueError(f"{scheme}/{rec['mask_npy']}: stone voxels differ from the manifest")
        lines.append(f"{scheme}: {manifest['split_sizes']} – load_manifest + pliki OK")
    from src.data.dataset_25d import KidneyStone25DEvalDataset
    from src.data.dataset_3d import KidneyStone3DEvalDataset

    for cls in (KidneyStone3DEvalDataset, KidneyStone25DEvalDataset):
        ds = cls(manifest_path=out / "main" / "manifest.json", split="val")
        sample = ds[0]
        lines.append(f"{cls.__name__}: {len(ds)} ROI, próbka {tuple(sample['image'].shape)}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", type=Path, default=paths.STONE_MASKS)
    parser.add_argument("--kidney-ref", type=Path, default=paths.ROI, help="untouched kidney-only ROI masks (04)")
    parser.add_argument("--decisions", type=Path, default=paths.VALIDATION_DECISIONS)
    parser.add_argument("--output", type=Path, default=paths.FINAL)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing export")
    parser.add_argument("--dry-run", action="store_true", help="only print the split, write nothing")
    args = parser.parse_args()

    rois, source_manifest = load_rois(args.masks, args.kidney_ref, args.decisions)
    patients, dropped = attach_patients(rois, args.output / "patient_splits.json")
    splits = build_splits(patients, args.seed)
    splits_json = {
        "dataset": "barlicki", "created": dt.date.today().isoformat(), "seed": args.seed,
        "source": "05_maski_kamieni + decyzje_walidacji.json",
        "stratification": "size class of the largest stone in the final masks (none/small/medium/large, "
                          f"{SMALL_MAX_MM3:g} / {MEDIUM_MAX_MM3:g} mm3) x scanner",
        "patient_level": True,
        "patients": len(patients),
        "excluded_patients": [{"patient_id": f"Kamica_nerkowa_{n}", "reason": r}
                              for n, r in sorted(sb.EXCLUDED_PATIENTS.items())] + dropped,
        "schemes": {
            "main": {"description": "70/15/15; test_extra never used for training",
                     "summary": split_summary(splits["main"]), "splits": splits["main"]},
            "scanner_lightspeed": {"description": f"train/val 85/15 on {sb.SCANNERS[0]} + {sb.SCANNERS[1]}; "
                                                  f"test = all {sb.TEST_SCANNER}",
                                   "summary": split_summary(splits["scanner_lightspeed"]),
                                   "splits": splits["scanner_lightspeed"]},
        },
    }
    for scheme in SCHEMES:
        print(f"\n== {scheme}")
        for split, t in splits_json["schemes"][scheme]["summary"].items():
            print(f"  {split:10} {t}")
    print(f"\nExcluded kidneys: {sum(1 for r in rois if 'exclusion' in r)}; patients out of the split: "
          f"{[p['patient_id'] for p in dropped]}")
    if args.dry_run:
        return 0

    out = args.output
    targets = [out / n for n in ("main", "scanner_lightspeed", "test_extra")]
    if any(t.exists() for t in targets):
        if not args.overwrite:
            parser.error(f"{out} already has an export; use --overwrite to replace it")
        for t in targets:
            shutil.rmtree(t, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    export(rois, source_manifest, {**splits, "excluded_patients": splits_json["excluded_patients"]},
           patients, out, args.masks, args.kidney_ref)
    (out / "patient_splits.json").write_text(json.dumps(splits_json, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    write_report(rois, splits_json, out / "eksport_raport.csv")
    write_readme(splits_json, rois, out / "README.md", args.masks, args.kidney_ref)
    print("\n".join(verify(out)))
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
