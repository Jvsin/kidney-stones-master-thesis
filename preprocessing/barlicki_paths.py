"""Folder layout of the Barlicki dataset (``datasets/barlicki``), one place for every script.

Each processing stage writes its result to its own numbered folder named after
the operation; earlier stages are never modified. The dataset root holds only
the plan and the patient-level summaries.

    datasets/barlicki/
    ├── PLAN.md                          plan and log of every step
    ├── PACJENCI_PODSUMOWANIE.md/.xlsx   per patient: status of the right / left kidney, notes
    ├── PROBLEMY_PRZED_MASKAMI.md        concrete problems to check before drawing stone masks
    ├── 00_dane_zrodlowe/                PACS download (dicom_pacs/), hospital Excel, consistency report
    ├── 01_wybor_serii_natywnej/         chosen native series per patient (hard links) + pacjenci.xlsx
    ├── 02_konwersja_nifti_ras/          NIfTI in RAS, HU int16
    ├── 03_segmentacja_nerek_totalseg/   TotalSegmentator masks (kidneys)
    ├── 04_wycinanie_roi_nerek/          resampled kidney ROIs .npy (kidney only) + review notes
    ├── podzial_wstepny/                 provisional patient split (final split after the stone masks)
    ├── 05_maski_kamieni/                copy of the ROIs with hand-drawn stone masks + validation decisions
    └── 06_zbior_koncowy/                final split and train/val/test sets for the models (snapshot of 05)
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "barlicki"

SOURCE = DATASET / "00_dane_zrodlowe"
ORIGINAL_DICOM = SOURCE / "dicom_pacs"
EXCEL_PATTERN = "kamica-nerkowa-BLI-*.xlsx"

SELECTION = DATASET / "01_wybor_serii_natywnej"
PATIENT_TABLE = SELECTION / "pacjenci.xlsx"

RAS = DATASET / "02_konwersja_nifti_ras"
RAS_MANIFEST = RAS / "manifest.json"

TOTALSEG = DATASET / "03_segmentacja_nerek_totalseg"
ROI_OVERRIDES = TOTALSEG / "roi_overrides.json"

ROI = DATASET / "04_wycinanie_roi_nerek"

SPLIT_DIR = DATASET / "podzial_wstepny"
SPLITS = SPLIT_DIR / "patient_splits.json"

STONE_MASKS = DATASET / "05_maski_kamieni"
VALIDATION_DECISIONS = STONE_MASKS / "decyzje_walidacji.json"
FINAL = DATASET / "06_zbior_koncowy"
FINAL_SPLITS = FINAL / "patient_splits.json"

PATIENT_SUMMARY = DATASET / "PACJENCI_PODSUMOWANIE"
PROBLEMS = DATASET / "PROBLEMY_PRZED_MASKAMI.md"


def hospital_excel(source: Path = SOURCE) -> Path:
    """Newest hospital export ``kamica-nerkowa-BLI-*.xlsx`` in ``source``."""
    found = sorted(Path(source).glob(EXCEL_PATTERN))
    if not found:
        raise FileNotFoundError(f"No {EXCEL_PATTERN} in {source}")
    return found[-1]
