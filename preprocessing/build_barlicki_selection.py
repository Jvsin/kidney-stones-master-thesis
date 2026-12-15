"""Select one native CT series per patient of the Barlicki dataset.

Reads ``datasets/barlicki/00_dane_zrodlowe/dicom_pacs/Kamica_nerkowa_N/<SeriesInstanceUID>/*.dcm``
and the hospital export ``00_dane_zrodlowe/kamica-nerkowa-BLI-*.xlsx`` (sheet
``Do_pobrania``; folder ``Kamica_nerkowa_N`` is row ``Lp. N``, checked by
StudyInstanceUID), and writes to ``datasets/barlicki/01_wybor_serii_natywnej/``:

* ``Kamica_nerkowa_N/dicom/*.dcm`` – the chosen series (hard links to the
  original files; copies if linking fails),
* ``Kamica_nerkowa_N/opis.txt`` – scan parameters, stone data and report text,
* ``pacjenci.xlsx`` / ``pacjenci.csv`` – one row per patient,
* ``README.md`` – what this step did, selection rules and column meanings.

Folder layout: ``preprocessing/barlicki_paths.py``.

The output contains radiology reports and lives in a directory ignored by Git.

Selection rule: CT series with ``ImageType`` ORIGINAL/PRIMARY/AXIAL and at least
30 images, without contrast (empty ``ContrastBolusAgent`` and no contrast phase
in ``SeriesDescription``); among them a soft-tissue kernel first, then the
thinnest slices, then the most images.
"""

import argparse
import html
import os
import re
import shutil
from collections import Counter
from pathlib import Path

import sys

import numpy as np
import pandas as pd
import pydicom

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import barlicki_paths as paths  # noqa: E402

SHEET = "Do_pobrania"

AUX_DESC = re.compile(
    r"results|smart ?prep|dose|scout|injector|localizer|topogram|screen ?save|exported|bolus|"
    r"monitoring|report|protocol|hrct|lung|p[łl]uc|klp|chest|thorax|sag|cor|kev|iodine|water|vue|angio|mip|vrt", re.I)
CONTRAST_DESC = re.compile(
    r"\+|c\+|tet|tęt|zyl|żył|pozn|późn|wrot|portal|art|ven|delay|\bmin|sek|^\s*contrast|^\s*kontrast\b", re.I)
NATIVE_DESC = re.compile(r"przed|pre ?contrast|bez kontr|natyw|native|przegl", re.I)
SOFT_KERNELS = {"STANDARD", "STND", "MD STND", "SOFT", "B30F", "B31F", "B30S", "BR40", "I30F"}

STONE_WORDS = re.compile(r"z[łl][oó]g|kamic|kamie[nń]|konkrement|odlew|hiperdens|hyperdens", re.I)
GALL_WORDS = re.compile(r"p[ęe]cherzyk|[żz][óo][łl]ci|p[żz]w|trzustk|[śs]linian", re.I)
URO_WORDS = re.compile(r"nerk|kielich|miedniczk|moczow|p[ęe]cherz moczow|\bNP\b|\bNL\b", re.I)
SIZE = re.compile(r"(\d+(?:[,.]\d+)?)\s*(?:x\s*(\d+(?:[,.]\d+)?)\s*)?(?:x\s*(\d+(?:[,.]\d+)?)\s*)?(mm|cm)", re.I)
MANY = re.compile(r"liczn|mnog|kilk|wiele|z[łl]ogi\b|z[łl]og[óo]w\b|z[łl]ogami", re.I)


def read_header(path: str):
    return pydicom.dcmread(path, stop_before_pixels=True, force=True)


def text(h, key) -> str:
    v = h.get(key)
    if v is None:
        return ""
    if isinstance(v, pydicom.multival.MultiValue):
        return "\\".join(str(x) for x in v)
    return str(v).strip()


def series_info(series_dir: Path) -> dict:
    files = sorted(f for f in series_dir.iterdir() if f.is_file())
    h = read_header(str(files[0]))
    image_type = [str(x).upper() for x in h.get("ImageType", [])]
    desc = text(h, "SeriesDescription")
    agent = text(h, "ContrastBolusAgent")
    if agent or CONTRAST_DESC.search(desc):
        phase = "kontrast"
    else:
        phase = "natywna"
    return {
        "dir": series_dir,
        "files": files,
        "n": len(files),
        "Modality": text(h, "Modality"),
        "SeriesInstanceUID": text(h, "SeriesInstanceUID") or series_dir.name,
        "SeriesNumber": text(h, "SeriesNumber"),
        "SeriesDescription": desc,
        "ImageType": "\\".join(image_type),
        "original_axial": len(image_type) >= 3 and image_type[0] == "ORIGINAL" and "AXIAL" in image_type,
        "ContrastBolusAgent": agent,
        "phase": phase,
        "native_by_name": bool(NATIVE_DESC.search(desc)),
        "SliceThickness": float(text(h, "SliceThickness") or "nan"),
        "ConvolutionKernel": text(h, "ConvolutionKernel"),
        "AcquisitionTime": text(h, "AcquisitionTime"),
    }


def choose(series: list[dict]) -> tuple[dict | None, list[dict], list[str]]:
    cands = [s for s in series if s["Modality"] == "CT" and s["n"] >= 30
             and s["original_axial"] and not AUX_DESC.search(s["SeriesDescription"])]
    native = [s for s in cands if s["phase"] == "natywna"]
    notes = []
    if not native:
        return None, cands, ["brak serii natywnej"]
    soft = [s for s in native if s["ConvolutionKernel"].upper() in SOFT_KERNELS]
    pool = soft or native
    if not soft:
        notes.append("brak serii natywnej z miękkim filtrem (kernel "
                     + "/".join(sorted({s["ConvolutionKernel"] for s in native})) + ") – do weryfikacji")
    best = min(pool, key=lambda s: (np.nan_to_num(s["SliceThickness"], nan=99), -s["n"]))
    if best["SliceThickness"] > 3:
        notes.append(f"seria natywna tylko w grubych warstwach ({best['SliceThickness']:g} mm)")
    if not best["native_by_name"] and any(s["phase"] == "kontrast" for s in cands):
        notes.append("faza natywna rozpoznana po braku znacznika ContrastBolusAgent (seria bez nazwy)")
    return best, cands, notes


def geometry(files: list[Path]) -> dict:
    zs, inst, rows = [], [], []
    for f in files:
        h = read_header(str(f))
        pos = h.get("ImagePositionPatient")
        if pos is not None:
            zs.append(float(pos[2]))
        inst.append(int(h.get("InstanceNumber", 0) or 0))
        rows.append(h)
    h = rows[0]
    ps = h.get("PixelSpacing", [None, None])
    out = {
        "Liczba warstw": len(files),
        "PixelSpacing mm": f"{float(ps[0]):.3f} x {float(ps[1]):.3f}" if ps[0] is not None else "",
        "Rozmiar obrazu": f"{text(h, 'Rows')} x {text(h, 'Columns')}",
        "kVp": text(h, "KVP"),
        "mA (średnio)": round(float(np.mean([float(r.get("XRayTubeCurrent") or 0) for r in rows])), 1),
        "RescaleSlope": text(h, "RescaleSlope"),
        "RescaleIntercept": text(h, "RescaleIntercept"),
        "Producent": text(h, "Manufacturer"),
        "Model aparatu": text(h, "ManufacturerModelName"),
        "Stacja": text(h, "StationName"),
        "Pozycja pacjenta": text(h, "PatientPosition"),
    }
    if len(zs) >= 2:
        z = np.sort(np.array(zs))
        dz = np.diff(z)
        out["Odstęp między warstwami mm"] = round(float(np.median(dz)), 3)
        out["Zakres osi z mm"] = round(float(z[-1] - z[0]), 1)
        uniform = bool(np.allclose(dz, np.median(dz), atol=0.01)) and len(set(np.round(z, 3))) == len(z)
        out["Warstwy równomierne"] = "TAK" if uniform else "NIE"
    else:
        out["Odstęp między warstwami mm"] = None
        out["Zakres osi z mm"] = None
        out["Warstwy równomierne"] = "brak danych"
    return out


ABBREV = re.compile(r"(?:^|[\s(])(?:śr|sr|dł|dl|ok|wlk|wielk|wielkości|średn|dług|długości|wym|kiel|bieg|max|maks|tj|np|pdp|seg|ew|gr|szer|wys|"
                    r"m\.in|cz|odc|pow|prz|ww|tt|o)\.$", re.I)
OTHER_LESION = re.compile(r"torbiel|guz|ognisk|w[ęe]z[łe]|zmian|naczyni|aort|t[ęe]tnic|pogrubi|poszerz|szer\.|"
                          r"wodonercz|zbiornik|p[łl]yn|nadnercz|przepuklin|mi[ęe]?[śs]niak|w[ąa]trob|[śs]ledzion", re.I)
NOT_STONE = re.compile(r"bez (cech |innych cech |widocznych |uchwytnych )?(kamicy|z[łl]og)|nie (stwierdza|uwidoczniono|"
                       r"wida[ćc]|zawiera)[^.]*?(z[łl]og|kamic)|nie zawiera uwapnionych", re.I)


def sentences(report: str) -> list[str]:
    """Split a report into sentences; do not break after abbreviations like "śr." or "dł."."""
    out = []
    for line in re.split(r"\n+", report or ""):
        buf = ""
        for piece in re.split(r"(?<=[.!?;])\s+", line.strip()):
            buf = f"{buf} {piece}".strip() if buf else piece
            if not ABBREV.search(buf) and not re.search(r"\d[.,]$", buf):
                out.append(buf)
                buf = ""
        if buf:
            out.append(buf)
    return [s for s in out if s]


def stone_sizes(sentence: str) -> list[str]:
    """Sizes from the clauses of a sentence that talk about a stone (not cysts, pelvis width etc.)."""
    sizes, in_stone = [], False
    for clause in re.split(r",(?!\d)|;", sentence):
        if STONE_WORDS.search(clause) and not NOT_STONE.search(clause):
            in_stone = True
        elif OTHER_LESION.search(clause) or NOT_STONE.search(clause):
            in_stone = False
        if not in_stone:
            continue
        for m in SIZE.finditer(clause):
            pre = clause[max(0, m.start() - 25):m.start()]
            if OTHER_LESION.search(pre) and not STONE_WORDS.search(pre):
                continue
            dims = [float(x.replace(",", ".")) for x in m.group(1, 2, 3) if x]
            if m.group(4).lower() == "cm":
                dims = [d * 10 for d in dims]
            sizes.append("x".join(f"{d:g}" for d in dims))
    return sizes


def stone_info(report: str) -> dict:
    frag = []
    for s in sentences(report):
        if not STONE_WORDS.search(s):
            continue
        if GALL_WORDS.search(s) and not URO_WORDS.search(s):
            continue
        if NOT_STONE.search(s) and not stone_sizes(s):
            continue
        frag.append(s)
    sizes = [x for s in frag for x in stone_sizes(s)]
    many = any(MANY.search(c) for s in frag for c in re.split(r",(?!\d)|;", s)
               if STONE_WORDS.search(c) and not NOT_STONE.search(c))
    est = len(sizes) if sizes else (1 if frag else 0)
    est_txt = f"{est}" if not many else f"≥{max(est, 2)} (opis: liczne/mnogie)"
    return {"Zdania o złogach (z opisu)": "\n".join(frag),
            "Wymiary złogów z opisu (mm)": "; ".join(sizes),
            "Szacowana liczba złogów (z opisu)": est_txt}


def link_or_copy(src: Path, dst: Path) -> str:
    if dst.exists():
        return "istnieje"
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "kopia"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--originals", type=Path, default=paths.ORIGINAL_DICOM, help="Kamica_nerkowa_N folders from PACS")
    ap.add_argument("--excel", type=Path, default=None, help="default: newest kamica-nerkowa-BLI-*.xlsx in 00_dane_zrodlowe")
    ap.add_argument("--out", type=Path, default=paths.SELECTION, help="patient folders and tables")
    ap.add_argument("--no-files", action="store_true", help="only write tables, do not link DICOM files")
    args = ap.parse_args()
    ds = args.originals
    excel = args.excel or paths.hospital_excel()
    out = base = args.out
    out.mkdir(parents=True, exist_ok=True)

    d = pd.read_excel(excel, SHEET)
    d["Lp."] = d["Lp."].astype(int)
    xl = d.set_index("Lp.")

    rows, cand_rows, skipped = [], [], []
    link_stats = Counter()
    folders = sorted((p for p in ds.iterdir() if p.is_dir() and re.fullmatch(r"Kamica_nerkowa_\d+", p.name)),
                     key=lambda p: int(p.name.split("_")[-1]))
    for folder in folders:
        n = int(folder.name.split("_")[-1])
        e = xl.loc[n].copy()
        e["Opis"] = html.unescape(e["Opis"]) if isinstance(e["Opis"], str) else e["Opis"]
        series = [series_info(s) for s in folder.iterdir() if s.is_dir() and any(s.iterdir())]
        study_uids = {text(read_header(str(s["files"][0])), "StudyInstanceUID") for s in series}
        best, cands, notes = choose(series)
        for s in cands:
            cand_rows.append({"Pacjent": folder.name, "SeriesInstanceUID": s["SeriesInstanceUID"],
                              "Nr serii": s["SeriesNumber"], "Opis serii": s["SeriesDescription"],
                              "Faza": s["phase"], "ContrastBolusAgent": s["ContrastBolusAgent"],
                              "Grubość warstwy mm": s["SliceThickness"], "Kernel": s["ConvolutionKernel"],
                              "Obrazów": s["n"], "Wybrana": "TAK" if s is best else ""})
        if best is None:
            reason = "brak obrazów CT (folder pusty lub tylko plik SR)" if not cands else "brak serii natywnej"
            skipped.append({"Pacjent": folder.name, "Lp.": n, "Lista": e["Lista"], "Powód": reason,
                            "Serie CT w folderze": "; ".join(f"{s['SeriesDescription'] or '(bez nazwy)'} [{s['n']}]"
                                                              for s in cands)})
            print(f"{folder.name}: pominięty – {reason}")
            continue
        if study_uids != {e["StudyInstanceUID"]}:
            notes.append("UWAGA: StudyInstanceUID niezgodny z Excelem")
        geo = geometry(best["files"])
        st = stone_info(e["Opis"])
        r = {
            "Pacjent": folder.name, "Lp. (Excel)": n, "Lista": e["Lista"],
            "Do weryfikacji": "TAK" if any("weryfik" in x or "UWAGA" in x for x in notes) else "",
            "Uwagi do wyboru serii": "; ".join(notes),
            "Folder DICOM": f"{folder.name}/dicom",
            "StudyInstanceUID (badanie)": e["StudyInstanceUID"],
            "SeriesInstanceUID (seria)": best["SeriesInstanceUID"],
            "Nr serii": best["SeriesNumber"],
            "Opis serii": best["SeriesDescription"],
            "Faza": best["phase"],
            "Grubość warstwy mm": best["SliceThickness"],
            "Kernel": best["ConvolutionKernel"],
            **geo,
            "Data badania": e["Data badania"], "Płeć": e["Płeć"], "Wiek": e["Wiek"],
            "Procedura (RIS)": e["Procedura (RIS)"],
            "Kontrast w badaniu (RIS)": e["Kontrast wg nazwy procedury RIS"],
            "Największy złóg mm": e["Największy złóg mm"], "Najmniejszy złóg mm": e["Najmniejszy złóg mm"],
            "Przedział wielkości": e["Przedział wielkości"],
            **{k: e[k] for k in ["Mnogie", "Odlewowa", "Lewa", "Prawa", "Obustronnie", "Kielich", "Miedniczka",
                                 "Gęstość HU w opisie", "Zastój / wodonercze", "Złóg w moczowodzie",
                                 "Złóg w pęcherzu"]},
            **st,
            "Rozpoznane terminy": e["Rozpoznane terminy"],
            "Opis": e["Opis"],
        }
        rows.append(r)

        pdir = out / folder.name
        if not args.no_files:
            ddir = pdir / "dicom"
            ddir.mkdir(parents=True, exist_ok=True)
            for f in best["files"]:
                link_stats[link_or_copy(f, ddir / f.name)] += 1
        pdir.mkdir(parents=True, exist_ok=True)
        write_patient_txt(pdir / "opis.txt", r)
        print(f"{folder.name}: {best['SeriesDescription'] or '(bez nazwy)'} {best['SliceThickness']:g} mm "
              f"{best['ConvolutionKernel']} [{best['n']}] {'; '.join(notes)}")

    df = pd.DataFrame(rows)
    df.drop(columns=["Opis"]).to_csv(base / "pacjenci.csv", index=False, encoding="utf-8-sig", sep=";")
    write_xlsx(base / "pacjenci.xlsx", df, pd.DataFrame(cand_rows), pd.DataFrame(skipped))
    write_readme(base / "README.md", df, pd.DataFrame(skipped))
    print(f"\nWybrano {len(df)} pacjentów, pominięto {len(skipped)}. Pliki: {dict(link_stats)}")


def write_patient_txt(path: Path, r: dict) -> None:
    def v(k):
        x = r.get(k)
        return "" if x is None or (isinstance(x, float) and np.isnan(x)) else x
    yn = lambda k: "tak" if v(k) == 1 else "nie"
    lines = [
        f"PACJENT: {r['Pacjent']}  (wiersz Lp. {r['Lp. (Excel)']} w Excelu, lista: {r['Lista']})",
        f"Badanie: {v('Data badania')}, {v('Procedura (RIS)')}; płeć {v('Płeć')}, wiek {v('Wiek')}",
        "",
        "== WYBRANA SERIA (folder dicom/) ==",
        f"SeriesInstanceUID: {r['SeriesInstanceUID (seria)']}",
        f"StudyInstanceUID:  {r['StudyInstanceUID (badanie)']}",
        f"Nr / opis serii:   {v('Nr serii')} / {v('Opis serii') or '(bez nazwy)'}   faza: {r['Faza']}",
        f"Grubość warstwy:   {r['Grubość warstwy mm']:g} mm, odstęp {v('Odstęp między warstwami mm')} mm, "
        f"warstw {r['Liczba warstw']}, zakres z {v('Zakres osi z mm')} mm, równomierne: {v('Warstwy równomierne')}",
        f"Piksel:            {v('PixelSpacing mm')} mm, obraz {v('Rozmiar obrazu')}",
        f"Kernel:            {v('Kernel')}",
        f"Aparat:            {v('Producent')} {v('Model aparatu')} (stacja {v('Stacja')}), {v('kVp')} kVp, "
        f"~{v('mA (średnio)')} mA",
        f"HU = piksel * {v('RescaleSlope')} + {v('RescaleIntercept')}",
    ]
    if r["Uwagi do wyboru serii"]:
        lines.append(f"Uwagi: {r['Uwagi do wyboru serii']}")
    lines += [
        "",
        "== ZŁOGI (z Excela) ==",
        f"Największy / najmniejszy: {v('Największy złóg mm')} / {v('Najmniejszy złóg mm')} mm "
        f"({v('Przedział wielkości')})",
        f"Mnogie: {yn('Mnogie')}, odlewowa: {yn('Odlewowa')}",
        f"Strona: lewa {yn('Lewa')}, prawa {yn('Prawa')}, obustronnie {yn('Obustronnie')}",
        f"Lokalizacja: kielich {yn('Kielich')}, miedniczka {yn('Miedniczka')}, "
        f"moczowód {yn('Złóg w moczowodzie')}, pęcherz {yn('Złóg w pęcherzu')}",
        f"Zastój / wodonercze: {yn('Zastój / wodonercze')}; gęstość HU podana w opisie: {yn('Gęstość HU w opisie')}",
        f"Szacowana liczba złogów (z opisu, orientacyjnie): {v('Szacowana liczba złogów (z opisu)')}",
        f"Wymiary w zdaniach o złogach: {v('Wymiary złogów z opisu (mm)')}",
        "",
        "== ZDANIA O ZŁOGACH ==",
        v("Zdania o złogach (z opisu)") or "(nie znaleziono – sprawdź pełny opis)",
        "",
        "== PEŁNY OPIS ==",
        str(v("Opis")),
        "",
    ]
    path.write_text("\n".join(map(str, lines)), encoding="utf-8")


def write_xlsx(path: Path, df: pd.DataFrame, cands: pd.DataFrame, skipped: pd.DataFrame) -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Pacjenci", index=False)
        cands.to_excel(w, sheet_name="Serie_kandydaci", index=False)
        skipped.to_excel(w, sheet_name="Pominieci", index=False)
    wb = load_workbook(path)
    wrap_cols = {"Zdania o złogach (z opisu)", "Opis", "Uwagi do wyboru serii", "Procedura (RIS)"}
    for ws in wb.worksheets:
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        hdr = [c.value for c in ws[1]]
        for c in ws[1]:
            c.font = Font(bold=True)
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for i, name in enumerate(hdr, 1):
            col = get_column_letter(i)
            if name in wrap_cols:
                ws.column_dimensions[col].width = 90 if name == "Zdania o złogach (z opisu)" else 60
                for cell in ws[col][1:]:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
            else:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in ws[col][:200])
                ws.column_dimensions[col].width = min(max(8, width + 2), 45)
        if ws.title == "Pacjenci" and "Do weryfikacji" in hdr:
            ci = hdr.index("Do weryfikacji")
            for row in ws.iter_rows(min_row=2):
                if row[ci].value == "TAK":
                    row[ci].fill = PatternFill("solid", fgColor="FFEB9C")
        if ws.title == "Serie_kandydaci" and "Wybrana" in hdr:
            ci = hdr.index("Wybrana")
            for row in ws.iter_rows(min_row=2):
                if row[ci].value == "TAK":
                    for c in row:
                        c.fill = PatternFill("solid", fgColor="C6EFCE")
    wb.save(path)


def write_readme(path: Path, df: pd.DataFrame, skipped: pd.DataFrame) -> None:
    thick = df["Grubość warstwy mm"].value_counts().sort_index()
    models = (df["Producent"].str.replace("GE MEDICAL SYSTEMS", "GE").str.replace("GE Medical Systems", "GE")
              + " " + df["Model aparatu"]).value_counts()
    kern = df["Kernel"].value_counts()
    ver = df[df["Do weryfikacji"] == "TAK"]
    md = [
        "# Etap 01 – wybór serii natywnej (zbiór Barlicki)",
        "",
        "**Czego dotyczy:** pacjenci z PACS mają po kilka serii (topogram, raport dawki, fazy z kontrastem, "
        "rekonstrukcje). Do masek i nauki potrzebna jest jedna natywna (bez kontrastu) seria TK na pacjenta. "
        "Ten etap ją wybiera, odkłada jej pliki DICOM do osobnego folderu pacjenta i zbiera w jednej tabeli "
        "parametry skanu oraz dane o złogach z opisu.",
        "",
        "**Wejście:** `../00_dane_zrodlowe/dicom_pacs/` (wszystkie serie) i `../00_dane_zrodlowe/kamica-nerkowa-BLI-*.xlsx`. "
        "**Następny etap:** `../02_konwersja_nifti_ras/`. Plan całego zbioru: `../PLAN.md`.",
        "",
        "Wygenerowano skryptem `preprocessing/build_barlicki_selection.py` – uruchom go ponownie po dograniu danych "
        "(`--no-files` = tylko tabele i `opis.txt`).",
        "",
        "> Zawiera opisy badań z pliku „tylko do użytku wewnętrznego”. Folder jest w `.gitignore`.",
        "",
        "## Zawartość",
        "",
        "- `Kamica_nerkowa_N/dicom/` – pliki DICOM wybranej serii (twarde dowiązania do oryginałów z "
        "`../00_dane_zrodlowe/dicom_pacs/`: nie zajmują dodatkowego miejsca, usunięcie tutaj nie usuwa oryginału).",
        "- `Kamica_nerkowa_N/opis.txt` – parametry skanu, dane o złogach, zdania o złogach i pełny opis.",
        "- `pacjenci.xlsx` – arkusze `Pacjenci` (wszystko w jednej tabeli), `Serie_kandydaci` "
        "(wszystkie rozważane serie, wybrana na zielono), `Pominieci`.",
        "- `pacjenci.csv` – to samo co arkusz `Pacjenci`, bez pełnego opisu (separator `;`).",
        "",
        "## Podsumowanie",
        "",
        f"- Pacjentów z wybraną serią: **{len(df)}** (wybrane: {(df['Lista'] == 'wybrane').sum()}, "
        f"rezerwa: {(df['Lista'] == 'rezerwa').sum()})",
        f"- Pominiętych: {len(skipped)} – " + ", ".join(f"{r['Pacjent']} ({r['Powód']})" for _, r in skipped.iterrows()),
        f"- Do ręcznej weryfikacji: {len(ver)} – " + (", ".join(ver["Pacjent"]) or "brak"),
        "- Grubość warstwy: " + ", ".join(f"{k:g} mm: {v}" for k, v in thick.items()),
        "- Kernel: " + ", ".join(f"{k}: {v}" for k, v in kern.items()),
        "- Aparaty: " + ", ".join(f"{k}: {v}" for k, v in models.items()),
        "",
        "## Co zostało zrobione",
        "",
        "1. Zgodność DICOM ↔ Excel sprawdzona przed wyborem (`../00_dane_zrodlowe/raport_zgodnosci_barlicki.md`).",
        "2. Wybór serii regułami poniżej; seria pacjenta 134 („STD-1.25”, filtr LUNG) obejmuje tylko klatkę "
        "piersiową – pacjent wykluczony później (krok 3 w `../PLAN.md`).",
        "3. Ręczna walidacja w `python tools\\view_barlicki.py` (obraz + opis + liczba złogów; oceny zapisuje do "
        "`walidacja.csv` w tym folderze): przejrzani pacjenci zgodni z opisem (2026-12-10).",
        "",
        "## Jak wybrano serię",
        "",
        "1. Tylko serie CT z `ImageType` = ORIGINAL/PRIMARY/AXIAL i ≥ 30 obrazami "
        "(odpada scout, raport dawki, zrzuty, rekonstrukcje syngo.via, SR).",
        "2. Tylko faza natywna: pusty znacznik `ContrastBolusAgent` i brak nazwy fazy kontrastowej w opisie serii.",
        "3. Najpierw miękki filtr (`STANDARD`), potem najcieńsze warstwy, potem najwięcej obrazów.",
        "",
        "## Kolumny tabeli `Pacjenci`",
        "",
        "| Kolumna | Znaczenie |",
        "|---|---|",
        "| Pacjent, Lp. (Excel), Lista | folder, wiersz w oryginalnym Excelu, lista wybrane/rezerwa |",
        "| Do weryfikacji, Uwagi do wyboru serii | czy wybór serii wymaga sprawdzenia i dlaczego |",
        "| StudyInstanceUID (badanie) | identyfikator **całego badania** (wspólny dla wszystkich serii pacjenta) |",
        "| SeriesInstanceUID (seria), Nr serii, Opis serii | identyfikator i numer **wybranej serii** |",
        "| Grubość warstwy mm, Odstęp między warstwami mm | grubość przekroju i odległość między środkami przekrojów "
        "(do resamplingu używaj odstępu) |",
        "| Liczba warstw, Zakres osi z mm, Warstwy równomierne | geometria wolumenu; NIE = przerwy/duplikaty warstw |",
        "| PixelSpacing mm, Rozmiar obrazu | rozmiar piksela w płaszczyźnie (x, y) i liczba pikseli |",
        "| Kernel | filtr rekonstrukcji (STANDARD = tkanki miękkie) |",
        "| Producent, Model aparatu, Stacja, kVp, mA | tomograf i parametry lampy |",
        "| RescaleSlope, RescaleIntercept | przeliczenie wartości pikseli na HU |",
        "| Największy / Najmniejszy złóg mm, Przedział wielkości | z Excela (wyciągnięte z opisu przez szpital) |",
        "| Mnogie, Odlewowa, Lewa, Prawa, Obustronnie, Kielich, Miedniczka, Złóg w moczowodzie, Złóg w pęcherzu, "
        "Zastój / wodonercze | flagi 0/1 z Excela – gdzie szukać złogów |",
        "| Zdania o złogach (z opisu) | zdania z opisu dotyczące złogów nerek / dróg moczowych "
        "(bez pęcherzyka żółciowego) – **najważniejsze przy rysowaniu masek** |",
        "| Wymiary złogów z opisu (mm), Szacowana liczba złogów | automatycznie wyciągnięte z tych zdań – "
        "orientacyjne (heurystyka), zawsze sprawdź zdania |",
        "| Opis | pełny opis radiologa |",
        "",
        "Opis nie podaje dokładnej liczby złogów dla każdego pacjenta – często pisze „liczne drobne złogi” "
        "albo tylko największy. Ostateczną liczbę ustalisz dopiero przy rysowaniu maski.",
        "",
    ]
    path.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
