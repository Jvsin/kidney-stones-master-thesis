"""Stone candidates in the Barlicki kidney ROIs and a list of ROIs worth reviewing.

    python tools/barlicki_roi_review.py          # -> preprocessed_roi/review_candidates.csv + review_summary.md

For every ROI of ``preprocessed_roi/manifest.json`` the script finds bright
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
from tools.split_barlicki import UNCERTAIN_PATIENTS  # noqa: E402

DATASET = ROOT / "datasets" / "barlicki"
SPACING = (0.75, 0.75, 1.25)
VOXEL_MM3 = float(np.prod(SPACING))
CANDIDATE_HU = 150.0
CANDIDATE_PEAK_HU = 200.0
SEARCH_MARGIN_MM = 5.0
BONE_MIN_EXTENT_MM = 15.0
LABEL_KIDNEY = 2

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
        sides = report_sides(sentences)
        expected, source = sides["stone"], "opis"
        if not expected:
            flags = {"L": row.get("Lewa") == 1 or row.get("Obustronnie") == 1,
                     "R": row.get("Prawa") == 1 or row.get("Obustronnie") == 1}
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
    return out


def load_table(dataset: Path) -> pd.DataFrame:
    return pd.read_excel(dataset / "pacjenci.xlsx", sheet_name="Pacjenci").set_index("Pacjent")


def _roi_candidates(task: tuple[str, dict]) -> tuple[str, list[dict]]:
    root, roi = task
    image = np.load(Path(root) / roi["image_npy"])
    mask = np.load(Path(root) / roi["mask_npy"])
    return f"{roi['patient_id']}_{roi['side']}", find_candidates(image, mask)[1]


def analyse(dataset: Path, workers: int = 8) -> pd.DataFrame:
    root = dataset / "preprocessed_roi"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    table = load_table(dataset)
    comps = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for number, (key, c) in enumerate(executor.map(_roi_candidates, [(str(root), r) for r in manifest["rois"]],
                                                       chunksize=4), start=1):
            comps[key] = c
            if number % 50 == 0:
                print(f"{number}/{len(manifest['rois'])}", flush=True)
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
    return pd.DataFrame(rows)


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
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    df = analyse(args.dataset, args.workers)
    root = args.dataset / "preprocessed_roi"
    df.to_csv(root / "review_candidates.csv", index=False, encoding="utf-8-sig", sep=";")
    write_summary(df, root / "review_summary.md")
    review = df[df["reasons"] != ""]
    print(f"ROI: {len(df)}, with candidates: {int((df['candidates'] > 0).sum())}, to review: {len(review)}")
    print(review["priority"].value_counts().sort_index().to_string())
    print(f"Saved: {root / 'review_candidates.csv'}, {root / 'review_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
