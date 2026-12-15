"""Stone candidates in the Barlicki kidney ROIs and a list of ROIs worth reviewing.

    python tools/barlicki_roi_review.py   # -> 04_wycinanie_roi_nerek/review_candidates.csv, review_summary.md, roi_notes.json

For every ROI of ``04_wycinanie_roi_nerek/manifest.json`` the script finds bright
foci that may be stones: voxels >= 150 HU inside the per-slice convex hull of
the kidney mask widened by 5 mm, grouped into 26-connected components with
peak >= 200 HU. TotalSegmentator leaves the renal sinus / pelvis outside the
kidney; the C-shaped kidney's convex hull covers them but not the spine or the
ribs (a plain 10-20 mm margin picked up bones). Stones at the ureteropelvic
junction or in the ureter can still lie outside - such reports are flagged.
This is only a preview of the semi-automatic masks of step 5, not a stone mask.

The candidates are compared with the RIS report, side by side (sides read
from the report sentences about stones and from the Excel flags), and every
ROI gets a list of review reasons, e.g. "report: stone on this side, no
candidate" or "candidate touches the ROI border". ROIs with reasons are
written to ``review_candidates.csv`` (all ROIs, with priority) and summarised
in ``review_summary.md``; ``tools/view_roi_barlicki.py --review`` walks through
them.
"""

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.morphology import convex_hull_image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.preprocess_barlicki_roi import STONES_OUTSIDE_KIDNEYS  # noqa: E402
from preprocessing import barlicki_paths as paths  # noqa: E402
from tools.split_barlicki import UNCERTAIN_PATIENTS  # noqa: E402

SPACING = (0.75, 0.75, 1.25)
VOXEL_MM3 = float(np.prod(SPACING))
CANDIDATE_HU = 150.0
CANDIDATE_PEAK_HU = 200.0
SEARCH_MARGIN_MM = 5.0
BONE_MIN_EXTENT_MM = 15.0
LABEL_KIDNEY = 2

# Reports whose side is wrong (stone seen in the other kidney); the report text is
# applied to the opposite side. Decisions of the user, see PLAN.md.
REPORT_SIDE_SWAPPED = {
    79: "opis: nerka prawa, złóg 13x10 mm w dolnym kielichu; w obrazie złóg ~11 mm w dolnym biegunie "
        "nerki lewej - opis stosujemy do nerki lewej (decyzja 2026-12-11)",
}

# Short notes from the table "Pacjenci szczególni" in datasets/barlicki/PLAN.md.
SPECIAL_NOTES = {
    11: "prawa nerka mała (23 ml), zepchnięta",
    13: "prawa nerka mała z cewnikiem, skolioza",
    29: "obie nerki powiększone, złogi do 36 mm",
    31: "dolne bieguny nerek przy granicy skanu (ROI P ucięte w Z)",
    34: "lewa nerka mała, marska",
    49: "stan po nefrektomii prawej",
    51: "złóg w moczowodzie prawym (poza ROI)",
    91: "nerka P przy brzegu pola skanu (ROI ucięte w X)",
    92: "nerka P blisko granicy skanu w Z",
    109: "małe marskie nerki ze zwapnieniami",
    119: "złóg w pęcherzu (poza ROI)",
    152: "jedyna nerka prawa",
    189: "prawa nerka usunięta",
    207: "część ROI L spoza pola skanu",
}

LEFT = re.compile(r"\blew(a|ej|y|ego|ym)\b|\bNL\b|lewostronn", re.I)
RIGHT = re.compile(r"\bpraw(a|ej|y|ego|ym)\b|\bNP\b|prawostronn", re.I)
BOTH = re.compile(r"obu nerk|obie nerki|obustronn|w nerkach", re.I)
STONE = re.compile(r"z[łl][oó]g|z[łl]og|kamic|kamie[nń]|konkrement|odlew", re.I)
NEGATION = re.compile(r"\bbez\b[^,;.]{0,40}(kamic|z[łl]og)|(kamic|z[łl]og)\w*[^,;.]{0,30}nie (uwidoczniono|stwierdza)|"
                      r"nie (uwidoczniono|stwierdza si[ęe])[^,;.]{0,30}(kamic|z[łl]og)", re.I)
# Clinical history, not findings.
HISTORY = re.compile(r"skierowani|wywiad|podejrzeni|stan po", re.I)
URETER = re.compile(r"moczowod|moczowód|miedniczkowo-moczow|ujści\w* miedniczk", re.I)


def patient_number(patient_id: str) -> int:
    return int(patient_id.rsplit("_", 1)[-1])


def kidney_hull(kidney: np.ndarray) -> np.ndarray:
    """Per axial slice convex hull of the kidney mask (covers the renal sinus / pelvis)."""
    hull = kidney.copy()
    zs = np.flatnonzero(kidney.any(axis=(0, 1)))
    for z in zs:
        if kidney[:, :, z].sum() >= 3:
            hull[:, :, z] |= convex_hull_image(kidney[:, :, z])
    return hull


def search_region(mask: np.ndarray, margin_mm: float = SEARCH_MARGIN_MM) -> tuple[np.ndarray, np.ndarray]:
    """(kidney hull, hull widened by ``margin_mm``)."""
    kidney = mask == LABEL_KIDNEY
    if not kidney.any():
        return kidney, kidney
    hull = kidney_hull(kidney)
    return hull, ndimage.distance_transform_edt(~hull, sampling=SPACING) <= margin_mm


def find_candidates(image: np.ndarray, mask: np.ndarray, threshold: float = CANDIDATE_HU,
                    peak: float = CANDIDATE_PEAK_HU, margin_mm: float = SEARCH_MARGIN_MM) -> tuple[np.ndarray, list[dict]]:
    """Labelled candidate components and their properties (ROI voxel coordinates X, Y, Z).

    Components outside the kidney hull itself (only in the margin) that are at
    least ``BONE_MIN_EXTENT_MM`` long are dropped: these are ribs lying against
    the kidney (checked on the ROIs where they were the largest "candidate").
    """
    kidney = mask == LABEL_KIDNEY
    if not kidney.any():
        return np.zeros(image.shape, dtype=np.int32), []
    hull, region = search_region(mask, margin_mm)
    bright = (image >= threshold) & region
    labeled, count = ndimage.label(bright, structure=np.ones((3, 3, 3), dtype=bool))
    components = []
    if count:
        index = np.arange(1, count + 1)
        sizes = ndimage.sum(bright, labeled, index)
        peaks = ndimage.maximum(image, labeled, index)
        slices = ndimage.find_objects(labeled)
        keep = np.zeros(count + 1, dtype=np.int32)
        for i, (size, top, sl) in enumerate(zip(sizes, peaks, slices), start=1):
            if top < peak:
                continue
            coords = np.argwhere(labeled[sl] == i) + np.array([s.start for s in sl])
            extent_mm = (coords.max(axis=0) - coords.min(axis=0) + 1) * np.array(SPACING)
            touches = bool((coords.min(axis=0) == 0).any() or (coords.max(axis=0) == np.array(image.shape) - 1).any())
            inside = bool(kidney[tuple(coords.T)].any())
            in_hull = bool(hull[tuple(coords.T)].any())
            if not in_hull and extent_mm.max() >= BONE_MIN_EXTENT_MM:
                continue
            keep[i] = len(components) + 1
            components.append({
                "voxels": int(size),
                "volume_mm3": round(float(size) * VOXEL_MM3, 1),
                "max_extent_mm": round(float(extent_mm.max()), 1),
                "peak_hu": int(top),
                "centroid": [int(v) for v in coords.mean(axis=0).round()],
                "touches_roi_border": touches,
                "overlaps_kidney_mask": inside,
            })
        labeled = keep[labeled]
    order = sorted(range(len(components)), key=lambda k: -components[k]["volume_mm3"])
    remap = np.zeros(len(components) + 1, dtype=np.int32)
    for new, old in enumerate(order, start=1):
        remap[old + 1] = new
    return remap[labeled], [components[k] for k in order]


def report_sides(sentences: str) -> dict[str, set]:
    """Sides with stones and sides described as stone-free, from report sentences about stones."""
    stone, free = set(), set()
    for sentence in str(sentences or "").splitlines():
        if HISTORY.search(sentence):
            continue
        for clause in re.split(r",(?!\d)|;|\s-\s", sentence):
            if not STONE.search(clause):
                continue
            sides = ({"L", "R"} if BOTH.search(clause) else set()) | \
                    ({"L"} if LEFT.search(clause) else set()) | ({"R"} if RIGHT.search(clause) else set())
            (free if NEGATION.search(clause) else stone).update(sides)
    return {"stone": stone, "free": free - stone}


def ureter_sides(sentences: str) -> set:
    """Sides with a stone at the ureteropelvic junction or in the ureter (may lie outside the ROI)."""
    sides = set()
    for sentence in str(sentences or "").splitlines():
        if HISTORY.search(sentence) or not URETER.search(sentence) or not STONE.search(sentence) \
                or NEGATION.search(sentence):
            continue
        found = ({"L"} if LEFT.search(sentence) else set()) | ({"R"} if RIGHT.search(sentence) else set())
        sides |= found or {"L", "R"}
    return sides


def patient_reasons(rois: list[dict], comps: dict[str, list[dict]], row: pd.Series | None) -> dict[str, tuple[int, list[str]]]:
    """Priority (lower = look first) and reasons for every ROI of one patient."""
    pid = rois[0]["patient_id"]
    n = patient_number(pid)
    out = {r["side"]: (9, []) for r in rois}

    def add(side: str, prio: int, text: str) -> None:
        if side in out:
            p, reasons = out[side]
            out[side] = (min(p, prio), reasons + [text])

    largest = {side: (c[0]["volume_mm3"] if c else 0.0) for side, c in comps.items()}
    if row is not None:
        sentences = row.get("Zdania o złogach (z opisu)")
        sides = patient_report_sides(sentences, n in REPORT_SIDE_SWAPPED)
        flags = {"L": row.get("Lewa") == 1 or row.get("Obustronnie") == 1,
                 "R": row.get("Prawa") == 1 or row.get("Obustronnie") == 1}
        if n in REPORT_SIDE_SWAPPED:
            swap = {"L": "R", "R": "L"}
            flags = {swap[s]: on for s, on in flags.items()}
        expected, source = sides["stone"], "opis"
        if not expected:
            expected, source = {s for s, on in flags.items() if on}, "flaga Excela"
        for side in out:
            if side in expected and not comps[side]:
                add(side, 1, f"{source}: złóg po tej stronie, brak kandydata")
            big = [c for c in comps[side] if c["volume_mm3"] >= 5]
            if side in sides["free"] and big:
                add(side, 3, f"opis: ta strona bez kamicy, a jest kandydat {big[0]['volume_mm3']:g} mm³ "
                             f"({big[0]['peak_hu']} HU) – zwapnienie?")
        if len(expected) == 1:
            said = next(iter(expected))
            other = "L" if said == "R" else "R"
            if other in largest and largest[other] >= 20 and largest[other] > 2 * largest.get(said, 0.0):
                add(other, 1, f"{source}: złóg tylko po stronie {said}, a największe ognisko ({largest[other]:g} mm³) "
                              f"jest po tej stronie – pomyłka strony w opisie albo zwapnienie?")
        for side in ureter_sides(sentences):
            add(side, 2, "opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI")
        if not expected and not any(comps.values()):
            for side in out:
                add(side, 4, "opis nie wskazuje strony, brak kandydata")
    for roi in rois:
        side = roi["side"]
        c = comps[side]
        if any(x["touches_roi_border"] for x in c):
            add(side, 2, "kandydat dotyka krawędzi ROI (złóg może wychodzić poza ROI)")
        if roi.get("roi_clipped_axes"):
            add(side, 2, "ROI ucięte granicą skanu: " + ",".join(roi["roi_clipped_axes"]))
        if len(c) >= 8:
            add(side, 5, f"dużo kandydatów ({len(c)}) – liczne drobne złogi albo zwapnienia")
        if n in UNCERTAIN_PATIENTS:
            add(side, 3, "niepewny opis: " + UNCERTAIN_PATIENTS[n])
        if n in SPECIAL_NOTES:
            add(side, 4, "pacjent szczególny: " + SPECIAL_NOTES[n])
        if pid in STONES_OUTSIDE_KIDNEYS:
            add(side, 4, "złóg poza nerkami: " + STONES_OUTSIDE_KIDNEYS[pid])
        if n in REPORT_SIDE_SWAPPED:
            add(side, 4, "strona w opisie poprawiona: " + REPORT_SIDE_SWAPPED[n])
    return out


LOCATIONS = (
    ("górna", re.compile(r"g[óo]rn\w*|biegun\w* g[óo]rn", re.I), "kielich / biegun górny"),
    ("środkowa", re.compile(r"[śs]rodkow\w*", re.I), "kielich środkowy"),
    ("dolna", re.compile(r"doln\w*", re.I), "kielich / biegun dolny"),
)
PELVIS = re.compile(r"miedniczk|\bUKM\b|ukm|wn[ęe]k|zatok|pole centraln|polu centraln", re.I)
STAGHORN = re.compile(r"odlew", re.I)
SIDE_NAME = {"L": "lewa", "R": "prawa"}


def side_findings(sentences: str, side: str, swapped: bool) -> dict[str, list]:
    """Report clauses about stones on one side (positive and negated), side inherited from the sentence."""
    swap = {"L": "R", "R": "L"} if swapped else {"L": "L", "R": "R"}
    found = {"stone": [], "free": []}
    for sentence in str(sentences or "").splitlines():
        if HISTORY.search(sentence):
            continue
        sentence_sides = ({"L", "R"} if BOTH.search(sentence) else set()) | \
                         ({"L"} if LEFT.search(sentence) else set()) | ({"R"} if RIGHT.search(sentence) else set())
        for clause in re.split(r",(?!\d)|;|\s-\s", sentence):
            if not STONE.search(clause):
                continue
            own = ({"L", "R"} if BOTH.search(clause) else set()) | \
                  ({"L"} if LEFT.search(clause) else set()) | ({"R"} if RIGHT.search(clause) else set())
            sides = {swap[s] for s in (own or sentence_sides)}
            if side in sides or not sides:
                kind = "free" if NEGATION.search(clause) else "stone"
                found[kind].append((clause.strip(), bool(sides)))
    return found


def patient_report_sides(sentences: str, swapped: bool = False) -> dict[str, set]:
    """Sides with stones and stone-free sides; a clause without a side takes the side of its sentence.

    "Nerka prawa z cewnikiem, w kielichu dolnym złóg ok. 5 mm." is a right-sided
    stone although the clause with the stone does not name the side
    (``report_sides`` reads clauses alone and missed such stones).
    """
    sides = {"stone": set(), "free": set()}
    for side in ("L", "R"):
        found = side_findings(sentences, side, swapped)
        if any(known for _, known in found["stone"]):
            sides["stone"].add(side)
        elif any(known for _, known in found["free"]):
            sides["free"].add(side)
    return sides


def build_note(roi: dict, comps: list[dict], thirds: dict, row: pd.Series | None, reasons: list[str]) -> dict:
    """Full report, a suggestion where to look and hint points for scripts/mask_editor.py."""
    from preprocessing.build_barlicki_selection import stone_sizes

    side = roi["side"]
    n = patient_number(roi["patient_id"])
    lines = [f"**{roi['patient_id']} – nerka {SIDE_NAME[side]}** (ROI {side})"]
    report = ""
    wanted_thirds: set[str] = set()
    expected = None
    if row is not None:
        report = str(row.get("Opis") or "")
        swapped = n in REPORT_SIDE_SWAPPED
        if swapped:
            lines.append("**Strona w opisie poprawiona:** " + REPORT_SIDE_SWAPPED[n])
        finds = side_findings(row.get("Zdania o złogach (z opisu)"), side, swapped)
        positive = [c for c, known in finds["stone"] if known]
        unknown = [c for c, known in finds["stone"] if not known]
        if positive:
            expected = True
            lines.append(f"**Opis – złogi po tej stronie ({len(positive)}):**")
            for clause in positive:
                sizes = stone_sizes(clause)
                where = [label for name, rx, label in LOCATIONS if rx.search(clause)]
                wanted_thirds |= {name for name, rx, _ in LOCATIONS if rx.search(clause)}
                extra = []
                if PELVIS.search(clause):
                    extra.append("miedniczka / wnęka – środek nerki od strony przyśrodkowej")
                    wanted_thirds.add("środkowa")
                if STAGHORN.search(clause):
                    extra.append("kamica odlewowa – złóg wypełnia kielichy i miedniczkę")
                if URETER.search(clause):
                    extra.append("moczowód / UPJ – przyśrodkowo, poniżej miedniczki; może być na krawędzi lub poza ROI")
                tag = "; ".join(where + extra + ([f"wymiary {', '.join(sizes)} mm"] if sizes else []))
                lines.append(f"  • „{clause}”" + (f"  → {tag}" if tag else ""))
        elif [c for c, known in finds["free"] if known]:
            expected = False
            lines.append("**Opis – ta strona bez kamicy:** " + "; ".join(f"„{c}”" for c, k in finds["free"] if k)
                         + " → oczekiwana pusta nerka (Shift+A), chyba że w obrazie jest pewny złóg.")
        else:
            lines.append("**Opis nie mówi wprost o tej stronie.**")
        if unknown:
            lines.append("Zdania o złogach bez strony: " + "; ".join(f"„{c}”" for c in unknown[:3]))
        flags = [f for f in ("Lewa", "Prawa", "Obustronnie", "Mnogie", "Odlewowa", "Kielich", "Miedniczka")
                 if row.get(f) == 1]
        size = row.get("Największy złóg mm")
        lines.append(f"Excel: największy złóg {'-' if pd.isna(size) else f'{size:g} mm'}, flagi: {', '.join(flags) or '-'} "
                     "(flagi bywają błędne)")
    if wanted_thirds and thirds:
        zr = ", ".join(f"{name} 1/3: Z {thirds[name]['z'][0]}–{thirds[name]['z'][1]}"
                       for name in ("górna", "środkowa", "dolna") if name in wanted_thirds and name in thirds)
        lines.append(f"**Gdzie szukać:** {zr}")
    hints = []
    if comps:
        lines.append(f"**Kandydaci w obrazie** (≥ {CANDIDATE_HU:g} HU, szczyt ≥ {CANDIDATE_PEAK_HU:g} HU): {len(comps)}")
        for i, c in enumerate(comps[:8], start=1):
            x, y, z = c["centroid"]
            third = next((name for name, th in thirds.items() if th["z"][0] <= z <= th["z"][1]), "poza nerką")
            match = " ✔ zgodne z opisem" if third in wanted_thirds else ""
            text = f"{c['volume_mm3']:g} mm³, ~{c['max_extent_mm']:g} mm, {c['peak_hu']} HU, {third} 1/3{match}"
            hints.append({"label": f"#{i}", "z": int(z), "y": int(y), "x": int(x), "text": text})
            lines.append(f"  #{i}: Z {z}, Y {y}, X {x} – {text}")
        if len(comps) > 8:
            lines.append(f"  … i {len(comps) - 8} mniejszych (J po zaznaczeniu, okno „Kamienie”)")
        if expected is False:
            lines.append("Opis: bez kamicy – kandydaci mogą być zwapnieniami (naczynia, torbiel); zaznacz tylko pewne złogi.")
    else:
        lines.append("**Brak kandydata w obrazie.**")
        if expected:
            lines.append("Złóg z opisu może być mały (< 4 mm, po interpolacji < 150 HU) albo poza otoczką nerki: "
                         "okno „Kamienie”, przejrzyj zakres Z wyżej, Smart Seed z progiem ~120–150 HU.")
    if expected and not comps:
        for name in sorted(wanted_thirds):
            if name in thirds:
                cx, cy, cz = thirds[name]["centre_xyz"]
                hints.append({"label": f"? {name}", "z": int(cz), "y": int(cy), "x": int(cx),
                              "text": f"środek {name} 1/3 nerki (z opisu)"})
    if reasons:
        lines.append("**Uwagi z przeglądu:** " + " | ".join(reasons))
    return {"report": report, "suggestion": "\n".join(lines), "hints": hints}


def load_table(table: Path = paths.PATIENT_TABLE) -> pd.DataFrame:
    return pd.read_excel(table, sheet_name="Pacjenci").set_index("Pacjent")


def kidney_thirds(mask: np.ndarray) -> dict[str, dict]:
    """Lower / middle / upper third of the kidney along Z (0 = feet) with the kidney centre in each."""
    kidney = mask == LABEL_KIDNEY
    zs = np.flatnonzero(kidney.any(axis=(0, 1)))
    if not len(zs):
        return {}
    z0, z1 = int(zs[0]), int(zs[-1])
    edges = np.linspace(z0, z1 + 1, 4).round().astype(int)
    out = {}
    for name, a, b in zip(("dolna", "środkowa", "górna"), edges[:-1], edges[1:]):
        part = np.argwhere(kidney[:, :, a:b])
        centre = part.mean(axis=0).round().astype(int) if len(part) else np.array([0, 0, 0])
        out[name] = {"z": [int(a), int(b) - 1], "centre_xyz": [int(centre[0]), int(centre[1]), int(centre[2]) + int(a)]}
    return out


def _roi_candidates(task: tuple[str, dict]) -> tuple[str, list[dict], dict]:
    root, roi = task
    image = np.load(Path(root) / roi["image_npy"])
    mask = np.load(Path(root) / roi["mask_npy"])
    return f"{roi['patient_id']}_{roi['side']}", find_candidates(image, mask)[1], kidney_thirds(mask)


def analyse(root: Path = paths.ROI, workers: int = 8, table_path: Path = paths.PATIENT_TABLE) -> pd.DataFrame:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    table = load_table(table_path)
    comps, thirds = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for number, (key, c, th) in enumerate(executor.map(_roi_candidates, [(str(root), r) for r in manifest["rois"]],
                                                           chunksize=4), start=1):
            comps[key] = c
            thirds[key] = th
            if number % 50 == 0:
                print(f"{number}/{len(manifest['rois'])}", flush=True)
    notes: dict[str, dict] = {}
    by_patient: dict[str, list[dict]] = {}
    for roi in manifest["rois"]:
        by_patient.setdefault(roi["patient_id"], []).append(roi)
    rows = []
    for pid, rois in sorted(by_patient.items(), key=lambda kv: patient_number(kv[0])):
        row = table.loc[pid] if pid in table.index else None
        reasons = patient_reasons(rois, {r["side"]: comps[f"{pid}_{r['side']}"] for r in rois}, row)
        for roi in sorted(rois, key=lambda r: r["side"]):
            c = comps[f"{pid}_{roi['side']}"]
            priority, why = reasons[roi["side"]]
            notes[f"{roi['split']}/{pid}_{roi['side']}"] = build_note(roi, c, thirds[f"{pid}_{roi['side']}"], row, why)
            rows.append({
                "roi": f"{pid}_{roi['side']}",
                "patient_id": pid,
                "side": roi["side"],
                "priority": priority if why else None,
                "reasons": " | ".join(why),
                "candidates": len(c),
                "candidates_ge_5mm3": sum(x["volume_mm3"] >= 5 for x in c),
                "largest_mm3": c[0]["volume_mm3"] if c else 0.0,
                "largest_extent_mm": c[0]["max_extent_mm"] if c else 0.0,
                "largest_peak_hu": c[0]["peak_hu"] if c else None,
                "total_mm3": round(sum(x["volume_mm3"] for x in c), 1),
                "excel_largest_mm": None if row is None or pd.isna(row["Największy złóg mm"]) else row["Największy złóg mm"],
            })
    return pd.DataFrame(rows), notes


def write_summary(df: pd.DataFrame, path: Path) -> None:
    review = df[df["reasons"] != ""].sort_values(["priority", "patient_id"],
                                                  key=lambda s: s.map(patient_number) if s.name == "patient_id" else s)
    with_c = df["candidates"] > 0
    lines = [
        "# Barlicki – ROI do przejrzenia",
        "",
        "Wygenerowano: `python tools\\barlicki_roi_review.py`. Przegląd: "
        "`python tools\\view_roi_barlicki.py --review`.",
        "",
        f"Kandydaci na złogi: woksele ≥ {CANDIDATE_HU:g} HU w otoczce wypukłej nerki (na każdym przekroju) "
        f"poszerzonej o {SEARCH_MARGIN_MM:g} mm, "
        f"ognisko z maksimum ≥ {CANDIDATE_PEAK_HU:g} HU (podgląd kroku 5, nie maska).",
        "",
        f"- ROI: {len(df)}, z kandydatem: {int(with_c.sum())}, bez kandydata: {int((~with_c).sum())}",
        f"- Pacjenci z kandydatem w co najmniej jednym ROI: "
        f"{df[with_c]['patient_id'].nunique()} / {df['patient_id'].nunique()}",
        f"- ROI do przejrzenia: **{len(review)}** "
        f"(priorytet 1: {int((review['priority'] == 1).sum())}, 2: {int((review['priority'] == 2).sum())}, "
        f"3: {int((review['priority'] == 3).sum())}, 4–5: {int((review['priority'] >= 4).sum())})",
        "",
        "Priorytety: 1 – opis mówi o złogu po tej stronie, a nie ma kandydata, albo największe ognisko jest "
        "po przeciwnej stronie niż w opisie; 2 – złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie, "
        "kandydat na krawędzi ROI, ROI ucięte; 3 – strona „bez kamicy” z kandydatem, niepewny opis; "
        "4 – pacjent szczególny, złóg poza nerką, strona nieznana; 5 – bardzo dużo kandydatów.",
        "",
        "| Prio | ROI | Kandydaci | Największy [mm³ / mm / HU] | Excel max [mm] | Powody |",
        "|---:|---|---:|---|---:|---|",
    ]
    for _, r in review.iterrows():
        largest = (f"{r['largest_mm3']:g} / {r['largest_extent_mm']:g} / {int(r['largest_peak_hu'])}"
                   if r["candidates"] else "–")
        excel = "–" if pd.isna(r["excel_largest_mm"]) else f"{r['excel_largest_mm']:g}"
        lines.append(f"| {int(r['priority'])} | {r['roi']} | {r['candidates']} | {largest} | {excel} | "
                     f"{r['reasons'].replace('|', ';')} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roi", type=Path, default=paths.ROI, help="folder with the ROI manifest.json (step 4)")
    parser.add_argument("--table", type=Path, default=paths.PATIENT_TABLE)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    df, notes = analyse(args.roi, args.workers, args.table)
    root = args.roi
    (root / "roi_notes.json").write_text(json.dumps({
        "description": "Notatki do ROI dla scripts/mask_editor.py: pełny opis badania i podpowiedzi, gdzie "
                       "szukać kamieni (z, y, x w układzie edytora). Generowane przez tools/barlicki_roi_review.py.",
        "rois": notes}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    df.to_csv(root / "review_candidates.csv", index=False, encoding="utf-8-sig", sep=";")
    write_summary(df, root / "review_summary.md")
    review = df[df["reasons"] != ""]
    print(f"ROI: {len(df)}, with candidates: {int((df['candidates'] > 0).sum())}, to review: {len(review)}")
    print(review["priority"].value_counts().sort_index().to_string())
    print(f"Saved: {root / 'review_candidates.csv'}, {root / 'review_summary.md'}, {root / 'roi_notes.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
