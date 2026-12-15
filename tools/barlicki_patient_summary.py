"""Patient-level summaries of the Barlicki dataset, written to the dataset root.

    python tools/barlicki_patient_summary.py

* ``PACJENCI_PODSUMOWANIE.md`` / ``.xlsx`` – every one of the 210 patients:
  status in the dataset, scanner, provisional split and, for the right and the
  left kidney separately, whether it has an ROI, what the report says (stone /
  stone-free / not described), stone sizes from the report, stone candidates in
  the image, review priority and the stone-mask review status; notes.
* ``PROBLEMY_PRZED_MASKAMI.md`` – concrete problems to check before / while
  drawing the stone masks, grouped by patient, most urgent first, each with
  the report text for that kidney and what to do.

Sources: ``01_wybor_serii_natywnej/pacjenci.xlsx``, ``03_segmentacja_nerek_totalseg/summary.json``,
``04_wycinanie_roi_nerek/{manifest.json, review_candidates.csv}`` (run
``tools/barlicki_roi_review.py`` first), ``podzial_wstepny/patient_splits.json``
and, when present, the mask editor state ``manual_review_state.json`` in
``05_maski_kamieni`` or ``04_wycinanie_roi_nerek``. Rerun after any of them
changes; the output files are overwritten.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import barlicki_paths as paths  # noqa: E402
from preprocessing.build_barlicki_selection import stone_sizes  # noqa: E402
from preprocessing.preprocess_barlicki_roi import STONES_OUTSIDE_KIDNEYS  # noqa: E402
from tools import barlicki_roi_review as review  # noqa: E402
from tools.split_barlicki import EXCLUDED_PATIENTS, UNCERTAIN_PATIENTS  # noqa: E402

SIDE_NAME = {"R": "prawa", "L": "lewa"}
EXCEL_SIDE_FLAG = {"R": "Prawa", "L": "Lewa"}
# Kidneys without an ROI for an anatomical reason (PLAN.md, "Pacjenci szczególni").
NO_KIDNEY = {
    (49, "R"): "nefrektomia prawa",
    (189, "R"): "nerka prawa usunięta",
    (152, "L"): "brak nerki lewej (jedyna nerka prawa)",
}
# Metadata-only remarks (no effect on images or masks).
METADATA_NOTES = {
    75: "Excel: wiek −63 (DICOM: 36 l.)",
    112: "data badania DICOM ≠ Excel o 1 dzień",
    208: "data badania DICOM ≠ Excel o 1 dzień",
    118: "brak płci w DICOM i w Excelu",
    204: "brak płci w DICOM i w Excelu",
    70: "pozycje warstw zaokrąglone (naprawione w kroku 1)",
    89: "pozycje warstw zaokrąglone (naprawione w kroku 1)",
    193: "pozycje warstw zaokrąglone (naprawione w kroku 1)",
    8: "InstanceNumber od stóp do głowy (obsłużone)",
}
# What was already established about a kidney during the reviews (decisions and findings).
KNOWN = {
    "Kamica_nerkowa_79_L": "DECYZJA 2026-12-11: opis (nerka prawa, złóg 13×10 mm w dolnym kielichu) stosujemy do "
                           "nerki lewej – w obrazie złóg ~11 mm (1532 HU) w dolnym biegunie L. Zaznaczyć go.",
    "Kamica_nerkowa_79_R": "DECYZJA 2026-12-11: opis dotyczy nerki lewej – prawa bez złogu (maska pusta, Shift+A), "
                           "chyba że w obrazie jest pewny złóg.",
    "Kamica_nerkowa_13_R": "znane: jasna struktura ~4000 mm³ / 2000 HU to cewnik (opis: „nerka prawa z cewnikiem”) – "
                           "NIE oznaczać jako kamień.",
    "Kamica_nerkowa_49_L": "znane: olbrzymia kamica odlewowa (kandydat ~114 cm³, seria natywna potwierdzona) – Smart Seed "
                           "z promieniem 50 mm albo kilka kliknięć; sprawdzić wycieki do kręgosłupa / żeber.",
}
# Oral or retained contrast in the bowel visible in the native series (report): bright bowel next to the kidney.
BOWEL_CONTRAST = {
    96: "seria natywna PO doustnym środku cieniującym (Gastrografina) – jasne jelito przy nerce to NIE kamień",
    109: "zalegający kontrast w jelicie grubym (do 380 HU, po wcześniejszym badaniu) – NIE oznaczać",
    142: "zalegający środek kontrastujący w jelicie grubym – NIE oznaczać",
}
for _n, _text in BOWEL_CONTRAST.items():
    for _side in ("L", "R"):
        KNOWN.setdefault(f"Kamica_nerkowa_{_n}_{_side}", "znane: " + _text)
# Things to decide before step 5.2 (proposals); kept here so the problem list is self-contained.
OPEN_DECISIONS = [
    "**Propozycje masek (krok 5.2):** wpisywać kandydatów do masek automatycznie (dobra propozycja = Shift+A) "
    "czy rysować od zera z samymi podpowiedziami?",
    "**Próg propozycji:** 130 HU jak w zbiorze chińskim?",
    "**Strona „bez kamicy” wg opisu:** maska pusta, kandydaci tylko jako podpowiedź?",
    "**Pacjenci z niepewnym opisem** (12, 27, 35, 47, 61, 64, 109, 144, 152, 163, 175): po obejrzeniu – pewny "
    "kamień (wraca do zwykłej stratyfikacji w kroku 6) czy zwapnienie / trudny negatyw (zostaje w `test` jako "
    "osobna grupa)?",
]


def patient_number(patient_id: str) -> int:
    return int(patient_id.rsplit("_", 1)[-1])


def short(text: str, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def md_cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def side_report(row: pd.Series, side: str, n: int) -> dict:
    """What the report says about one kidney: status, source, clauses, sizes, places."""
    swapped = n in review.REPORT_SIDE_SWAPPED
    finds = review.side_findings(row.get("Zdania o złogach (z opisu)"), side, swapped)
    positive = [c for c, known in finds["stone"] if known]
    negative = [c for c, known in finds["free"] if known]
    unknown = [c for c, known in finds["stone"] if not known]
    flag_side = {"R": "L", "L": "R"}[side] if swapped else side
    flag = row.get(EXCEL_SIDE_FLAG[flag_side]) == 1 or row.get("Obustronnie") == 1
    if positive:
        status, source = "kamica", "opis"
    elif negative:
        status, source = "bez kamicy", "opis"
    elif flag:
        status, source = "kamica", "flaga Excela"
    elif unknown:
        status, source = "kamica? (strona nieznana)", "opis"
    else:
        status, source = "nie opisano", ""
    sizes, places = [], []
    for clause in positive:
        sizes += stone_sizes(clause)
        places += [name for name, rx, _ in review.LOCATIONS if rx.search(clause)]
        if review.PELVIS.search(clause):
            places.append("miedniczka")
        if review.URETER.search(clause):
            places.append("UPJ/moczowód")
        if review.STAGHORN.search(clause):
            places.append("odlew")
    return {"status": status, "source": source, "clauses": positive or negative or unknown,
            "sizes": list(dict.fromkeys(sizes)), "places": list(dict.fromkeys(places))}


def load_review_state() -> tuple[dict, str]:
    for root in (paths.STONE_MASKS, paths.ROI):
        path = root / "manual_review_state.json"
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload.get("rois", payload), root.name
    return {}, ""


def collect() -> tuple[pd.DataFrame, dict]:
    table = pd.read_excel(paths.PATIENT_TABLE, sheet_name="Pacjenci").set_index("Pacjent")
    skipped = pd.read_excel(paths.PATIENT_TABLE, sheet_name="Pominieci")
    totalseg = json.loads((paths.TOTALSEG / "summary.json").read_text(encoding="utf-8"))["patients"]
    manifest = json.loads((paths.ROI / "manifest.json").read_text(encoding="utf-8"))
    candidates = pd.read_csv(paths.ROI / "review_candidates.csv", sep=";", encoding="utf-8-sig").set_index("roi")
    splits = json.loads(paths.SPLITS.read_text(encoding="utf-8"))
    state, state_root = load_review_state()
    rois = {(r["patient_id"], r["side"]): r for r in manifest["rois"]}
    assigned: dict[str, dict] = {}
    for scheme, data in splits["schemes"].items():
        for split, items in data["splits"].items():
            for item in items:
                assigned.setdefault(item["patient_id"], {})[scheme] = split
                assigned[item["patient_id"]].setdefault("reason", item.get("reason") or "")

    rows, details = [], {}
    pids = list(table.index) + [p for p in skipped["Pacjent"] if p not in table.index]
    for pid in sorted(pids, key=patient_number):
        n = patient_number(pid)
        notes = []
        if pid not in table.index:
            reason = skipped.loc[skipped["Pacjent"] == pid, "Powód"].iloc[0]
            rows.append({"Pacjent": pid, "Nr": n, "Status w zbiorze": "brak obrazów CT", "Uwagi": reason})
            continue
        row = table.loc[pid]
        if n in EXCLUDED_PATIENTS:
            status = "WYKLUCZONY"
            notes.append(EXCLUDED_PATIENTS[n])
        elif assigned.get(pid, {}).get("main") == "test_extra":
            status = "test_extra (seria 5 mm)"
        else:
            status = "w zbiorze"
        if n in review.REPORT_SIDE_SWAPPED:
            notes.append("strona w opisie poprawiona: " + review.REPORT_SIDE_SWAPPED[n])
        if n in UNCERTAIN_PATIENTS:
            notes.append("niepewny opis: " + UNCERTAIN_PATIENTS[n])
        if n in review.SPECIAL_NOTES:
            notes.append(review.SPECIAL_NOTES[n])
        if pid in STONES_OUTSIDE_KIDNEYS:
            notes.append("poza ROI nerek: " + STONES_OUTSIDE_KIDNEYS[pid])
        if n in METADATA_NOTES:
            notes.append("metadane: " + METADATA_NOTES[n])
        size = row.get("Największy złóg mm")
        out = {
            "Pacjent": pid, "Nr": n, "Status w zbiorze": status,
            "Aparat": str(row["Model aparatu"]),
            "Warstwa mm": float(row["Odstęp między warstwami mm"]), "Kernel": row["Kernel"],
            "Podział wstępny main": assigned.get(pid, {}).get("main", "–"),
            "Podział wstępny scanner": assigned.get(pid, {}).get("scanner_lightspeed", "–"),
            "Największy złóg Excel mm": None if pd.isna(size) else float(size),
        }
        volumes = totalseg.get(pid, {}).get("volumes_ml", {})
        for side in ("R", "L"):
            key = f"{pid}_{side}"
            rep = side_report(row, side, n)
            roi = rois.get((pid, side))
            cand = candidates.loc[key] if key in candidates.index else None
            prio = None if cand is None or pd.isna(cand["priority"]) else int(cand["priority"])
            if roi is not None:
                roi_text = "tak"
            elif n in EXCLUDED_PATIENTS:
                roi_text = "nie (pacjent wykluczony)"
            else:
                roi_text = "nie (" + NO_KIDNEY.get((n, side), "brak nerki ≥ 15 ml") + ")"
            mask_status = ""
            if roi is not None:
                mask_status = state.get(f"{roi['split']}/{key}", {}).get("status", "pending") if state_root else "nie zaczęto"
            p = "P" if side == "R" else "L"
            out.update({
                f"{p}: ROI": roi_text,
                f"{p}: nerka ml": volumes.get("kidney_right" if side == "R" else "kidney_left"),
                f"{p}: opis": rep["status"] + (f" ({rep['source']})" if rep["source"] else ""),
                f"{p}: złogi z opisu": "; ".join(filter(None, [", ".join(rep["sizes"]) + " mm" if rep["sizes"] else "",
                                                             ", ".join(rep["places"])])),
                f"{p}: kandydaci": None if cand is None else int(cand["candidates"]),
                f"{p}: największy kandydat": "" if cand is None or not cand["candidates"] else
                    f"{cand['largest_mm3']:g} mm³ / ~{cand['largest_extent_mm']:g} mm / {int(cand['largest_peak_hu'])} HU",
                f"{p}: przegląd (priorytet)": prio,
                f"{p}: maska kamieni": mask_status,
            })
            details[key] = {"report": rep, "candidates": cand, "priority": prio, "roi": roi,
                            "reasons": "" if cand is None or pd.isna(cand["reasons"]) else cand["reasons"]}
        out["Uwagi"] = " | ".join(notes)
        rows.append(out)
    df = pd.DataFrame(rows)
    return df, {"details": details, "table": table, "state_root": state_root}


def kidney_cell(r: pd.Series, p: str) -> str:
    roi = r.get(f"{p}: ROI")
    if not isinstance(roi, str):
        return "–"
    if roi != "tak":
        return f"*{roi}*"
    parts = []
    opis = r[f"{p}: opis"]
    parts.append(f"**{opis}**" if opis.startswith("kamica") else opis)
    if r[f"{p}: złogi z opisu"]:
        parts[-1] += f" – {r[f'{p}: złogi z opisu']}"
    cand = r[f"{p}: kandydaci"]
    if pd.notna(cand):
        parts.append(f"kand. {int(cand)}" + (f" ({r[f'{p}: największy kandydat'].split(' / ')[0]})" if cand else ""))
    if pd.notna(r[f"{p}: przegląd (priorytet)"]):
        parts.append(f"⚠ P{int(r[f'{p}: przegląd (priorytet)'])}")
    if r[f"{p}: maska kamieni"] not in ("", "nie zaczęto"):
        parts.append(f"maska: {r[f'{p}: maska kamieni']}")
    return " · ".join(parts)


def write_summary_md(df: pd.DataFrame, info: dict, path: Path) -> None:
    present = df[df["Status w zbiorze"] != "brak obrazów CT"]
    usable = present[present["Status w zbiorze"] != "WYKLUCZONY"]
    kid = []
    for p in ("P", "L"):
        kid.append(usable[[f"{p}: ROI", f"{p}: opis", f"{p}: kandydaci", f"{p}: przegląd (priorytet)"]]
                   .set_axis(["roi", "opis", "kand", "prio"], axis=1))
    kid = pd.concat(kid)
    with_roi = kid[kid["roi"] == "tak"]
    by_report = with_roi["opis"].str.replace(r" \(.*", "", regex=True).value_counts()
    state = info["state_root"]
    lines = [
        "# Barlicki – podsumowanie pacjentów",
        "",
        "Wygenerowano: `python tools\\barlicki_patient_summary.py` (nadpisuje plik; to samo z osobnymi kolumnami do "
        "filtrowania: `PACJENCI_PODSUMOWANIE.xlsx`). Plan i decyzje: `PLAN.md`, problemy przed maskami: "
        "`PROBLEMY_PRZED_MASKAMI.md`.",
        "",
        f"- Pacjenci w eksporcie szpitala: **{len(df)}**; bez obrazów CT: {len(df) - len(present)}; "
        f"wykluczeni: {(present['Status w zbiorze'] == 'WYKLUCZONY').sum()}; "
        f"w zbiorze: **{len(usable)}** (w tym `test_extra`: {(usable['Status w zbiorze'] != 'w zbiorze').sum()}).",
        f"- Nerki z ROI: **{len(with_roi)}**; wg opisu: " + ", ".join(f"{k}: {v}" for k, v in by_report.items()) + ".",
        f"- Nerki z kandydatem w obrazie: {int((with_roi['kand'] > 0).sum())}; do przejrzenia przed maskami: "
        f"**{int(with_roi['prio'].notna().sum())}** (szczegóły: `PROBLEMY_PRZED_MASKAMI.md`).",
        "- Status masek kamieni: " + (f"z `{state}/manual_review_state.json`." if state else "jeszcze nie zaczęte."),
        "",
        "Komórka nerki: **status z opisu** (źródło) – wymiary i miejsce złogów z opisu · liczba kandydatów w obrazie "
        "(≥ 150 HU, największy) · ⚠ P1–P5 = priorytet przeglądu · status maski. *Kursywa* = brak ROI. "
        "„flaga Excela” – opis nie podaje strony wprost, stronę wzięto z flag szpitala (bywają błędne).",
        "",
        "| Pacjent | Status | Aparat, warstwa | Podział wstępny (main / scanner) | Excel max | Nerka prawa | Nerka lewa | Uwagi |",
        "|---|---|---|---|---:|---|---|---|",
    ]
    for _, r in df.iterrows():
        if r["Status w zbiorze"] == "brak obrazów CT":
            lines.append(f"| {r['Nr']} | brak obrazów CT | – | – | – | – | – | {md_cell(r['Uwagi'])} |")
            continue
        size = "–" if pd.isna(r["Największy złóg Excel mm"]) else f"{r['Największy złóg Excel mm']:g} mm"
        lines.append(
            f"| {r['Nr']} | {r['Status w zbiorze']} | {r['Aparat']}, {r['Warstwa mm']:g} mm | "
            f"{r['Podział wstępny main']} / {r['Podział wstępny scanner']} | {size} | "
            f"{md_cell(kidney_cell(r, 'P'))} | {md_cell(kidney_cell(r, 'L'))} | {md_cell(short(r['Uwagi'], 220))} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_xlsx(df: pd.DataFrame, path: Path) -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    df.to_excel(path, sheet_name="Pacjenci", index=False)
    wb = load_workbook(path)
    ws = wb["Pacjenci"]
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    widths = {"Uwagi": 80, "P: złogi z opisu": 24, "L: złogi z opisu": 24, "P: opis": 22, "L: opis": 22,
              "P: największy kandydat": 26, "L: największy kandydat": 26, "P: ROI": 18, "L: ROI": 18}
    fills = {"kamica": "FCE4D6", "bez kamicy": "E2EFDA"}
    header = [c.value for c in ws[1]]
    for i, name in enumerate(header, start=1):
        ws.column_dimensions[get_column_letter(i)].width = widths.get(name, max(10, min(len(str(name)) + 2, 26)))
        ws.cell(1, i).font = Font(bold=True)
        ws.cell(1, i).alignment = Alignment(wrap_text=True, vertical="top")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            name = header[cell.column - 1]
            if name == "Uwagi":
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            if name.endswith(": opis") and isinstance(cell.value, str):
                fill = fills.get(cell.value.split(" (")[0])
                if fill:
                    cell.fill = PatternFill("solid", fgColor=fill)
            if name.endswith("przegląd (priorytet)") and cell.value is not None:
                cell.fill = PatternFill("solid", fgColor="FFC7CE" if cell.value <= 2 else "FFEB9C")
    wb.save(path)


ACTIONS = [
    (r"brak kandydata", "Znaleźć złóg z opisu{where}. Najczęściej to mały złóg, który po interpolacji ma < 150 HU – "
                        "okno „Kamienie”, Smart Seed z progiem ~120–150 HU. Jeśli go w obrazie nie ma: maska pusta + "
                        "Shift+F z notatką „brak złogu z opisu”."),
    (r"największe ognisko", "Ocenić największe ognisko po tej stronie: złóg (wtedy opis ma pomyloną stronę – jak u 79 – "
                            "zaznaczyć i zapisać decyzję w PLAN.md) czy zwapnienie / cewnik / naczynie (nie zaznaczać)."),
    (r"miedniczkowo-moczowodow", "Złóg w UPJ / moczowodzie: sprawdzić, czy mieści się w ROI. W ROI – zaznaczyć; "
                                 "poza ROI – nic nie robić (zostaje w `stones_outside_kidney_rois`)."),
    (r"dotyka krawędzi ROI", "Kandydat na krawędzi ROI – sprawdzić, czy złóg nie jest ucięty ramką; jeśli tak, ręczne "
                             "ROI w `view_totalseg_barlicki.py` i `preprocess_barlicki_roi.py --update`."),
    (r"ROI ucięte", "ROI ucięte granicą skanu – sprawdzić, czy złogi z opisu są w obrazie (część nerki może być poza "
                    "skanem); brakujące odnotować Shift+F."),
    (r"bez kamicy, a jest kandydat", "Opis: strona bez kamicy, a w obrazie jest jasne ognisko – zwapnienie (naczynie, "
                                     "torbiel) czy przeoczony złóg? Zaznaczać tylko pewny złóg."),
    (r"niepewny opis", "Rozstrzygnąć: kamień czy zwapnienie. Zaznaczyć wg najlepszej oceny + Shift+F z notatką "
                       "„kamień?” albo „zwapnienie – hard negative”."),
    (r"dużo kandydatów", "Wiele ognisk – liczne drobne złogi czy zwapnienia (nefrokalcynoza, naczynia)? Przejrzeć "
                         "każde (J w `view_roi_barlicki.py`)."),
    (r"opis nie wskazuje strony", "Opis nie mówi, po której stronie jest złóg, a kandydatów brak – przejrzeć obie nerki."),
]


def report_where(rep: dict) -> list[str]:
    where = []
    if rep["sizes"]:
        where.append(", ".join(rep["sizes"]) + " mm")
    if rep["places"]:
        where.append(", ".join(rep["places"]))
    return where


def problem_actions(d: dict) -> list[str]:
    """Review reasons of one kidney, each followed by the concrete action from ACTIONS."""
    where = report_where(d["report"])
    items, done = [], set()
    for reason in [x.strip() for x in d["reasons"].split("|") if x.strip()]:
        for pattern, action in ACTIONS:
            if re.search(pattern, reason) and pattern not in done:
                done.add(pattern)
                items.append(f"[{reason}] → " + action.format(where=f" ({'; '.join(where)})" if where else ""))
                break
        else:
            items.append(reason)
    return items


def write_editor_problems(info: dict) -> Path:
    """``review_problems.json`` for scripts/mask_editor.py: priority, known decisions and actions per ROI.

    Written next to the masks being edited (05, or 04 before 05 exists); keys as ``mio.roi_key``.
    """
    root = paths.STONE_MASKS if (paths.STONE_MASKS / "manifest.json").is_file() else paths.ROI
    rois = {}
    for key, d in info["details"].items():
        if d["roi"] is None:
            continue
        n = patient_number(key.rsplit("_", 1)[0])
        items = problem_actions(d)
        known = [KNOWN[key]] if key in KNOWN else []
        if n in UNCERTAIN_PATIENTS:
            known.append("niepewny opis: " + UNCERTAIN_PATIENTS[n])
        if not (items or known):
            continue
        rois[f"{d['roi']['split']}/{key}"] = {"priority": d["priority"], "items": items, "known": known}
    path = root / "review_problems.json"
    path.write_text(json.dumps({
        "description": "Problemy do przejrzenia (jak PROBLEMY_PRZED_MASKAMI.md) dla scripts/mask_editor.py. "
                       "Generowane przez tools/barlicki_patient_summary.py – nie edytować ręcznie.",
        "rois": rois}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def write_problems(df: pd.DataFrame, info: dict, path: Path) -> None:
    details, table = info["details"], info["table"]
    by_patient: dict[str, list[str]] = {}
    for key, d in details.items():
        if d["reasons"] or key in KNOWN:
            by_patient.setdefault(key.rsplit("_", 1)[0], []).append(key)
    order = sorted(by_patient, key=lambda pid: (min((details[k]["priority"] or 9) for k in by_patient[pid]),
                                                patient_number(pid)))
    counts = pd.Series([details[k]["priority"] for keys in by_patient.values() for k in keys]).value_counts()
    lines = [
        "# Barlicki – problemy do przejrzenia przed maskami kamieni",
        "",
        "Wygenerowano: `python tools\\barlicki_patient_summary.py` (nadpisuje plik – postęp zapisuj w edytorze: "
        "Shift+A / Ctrl+S / Shift+F z notatką; decyzje dopisuj do tabeli „Pacjenci szczególni” w `PLAN.md`).",
        "",
        "Podgląd: `python tools\\view_roi_barlicki.py 79L` (albo `--review` – po kolei wg priorytetu). "
        "Rysowanie: `mask_editor.py` – panel „Opis i podpowiedzi”, G = następna podpowiedź.",
        "",
        f"**Nerek do przejrzenia: {sum(len(v) for v in by_patient.values())} u {len(by_patient)} pacjentów** "
        f"(P1: {int(counts.get(1, 0))}, P2: {int(counts.get(2, 0))}, P3: {int(counts.get(3, 0))}, "
        f"P4–5: {int(counts.get(4, 0) + counts.get(5, 0))}). "
        "P1 – opis i obraz się nie zgadzają (brak złogu z opisu albo złóg po drugiej stronie); P2 – złóg może być "
        "na krawędzi / poza ROI; P3 – kamień czy zwapnienie; P4 – pacjent szczególny (informacyjnie); "
        "P5 – bardzo dużo ognisk.",
        "",
        "## Do decyzji przed rozpoczęciem masek",
        "",
        *[f"{i}. {d}" for i, d in enumerate(OPEN_DECISIONS, start=1)],
        "",
        "## Kamienie poza ROI nerek (nie do zaznaczenia – tylko informacja)",
        "",
        *[f"- **{patient_number(pid)}** – {text}" for pid, text in
          sorted(STONES_OUTSIDE_KIDNEYS.items(), key=lambda kv: patient_number(kv[0]))],
        "",
        "## Pacjenci – po kolei wg priorytetu",
        "",
    ]
    for pid in order:
        n = patient_number(pid)
        row = table.loc[pid]
        size = row.get("Największy złóg mm")
        head = f"### {n}" + (" – WYKLUCZONY" if n in EXCLUDED_PATIENTS else "")
        lines += [head, "",
                  f"{row['Model aparatu']}, warstwa {float(row['Odstęp między warstwami mm']):g} mm · Excel: "
                  f"największy złóg {'–' if pd.isna(size) else f'{size:g} mm'}"
                  + (" · **niepewny opis:** " + UNCERTAIN_PATIENTS[n] if n in UNCERTAIN_PATIENTS else ""), ""]
        sentences = str(row.get("Zdania o złogach (z opisu)") or "").strip()
        if sentences and sentences != "nan":
            lines += ["> " + short(s, 400) for s in sentences.splitlines() if s.strip()] + [""]
        for key in sorted(by_patient[pid], key=lambda k: k[-1] == "L"):
            d = details[key]
            side = key[-1]
            prio = d["priority"]
            cand = d["candidates"]
            rep = d["report"]
            label = f"**Nerka {SIDE_NAME[side]} ({side})**" + (f" – P{prio}" if prio else "")
            where = report_where(rep)
            info_bits = [f"{rep['source'] or 'opis'}: {rep['status']}" + (f" – {'; '.join(where)}" if where else "")]
            if cand is not None:
                info_bits.append("kandydatów: 0" if not cand["candidates"] else
                                 f"kandydatów: {int(cand['candidates'])}, największy {cand['largest_mm3']:g} mm³ / "
                                 f"~{cand['largest_extent_mm']:g} mm / {int(cand['largest_peak_hu'])} HU")
            lines.append(f"- {label}: " + "; ".join(info_bits))
            if key in KNOWN:
                lines.append(f"  - ✔ {KNOWN[key]}")
            lines += [f"  - {item}" for item in problem_actions(d)]
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    df, info = collect()
    write_summary_md(df, info, paths.PATIENT_SUMMARY.with_suffix(".md"))
    write_summary_xlsx(df, paths.PATIENT_SUMMARY.with_suffix(".xlsx"))
    write_problems(df, info, paths.PROBLEMS)
    print(f"Editor problems: {write_editor_problems(info)}")
    print(f"Patients: {len(df)}. Saved: {paths.PATIENT_SUMMARY.with_suffix('.md')}, .xlsx, {paths.PROBLEMS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
