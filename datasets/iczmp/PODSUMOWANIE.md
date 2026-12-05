# ICZMP – podsumowanie wykonanej pracy

Stan na 2026-12-05. Lista kroków do odhaczania: `PLAN.md`; instrukcja
rysowania masek: `MASKI_INSTRUKCJA.md`; twój przegląd: `NOTATKI ICZMP.txt`.

## Wynik w skrócie

| | |
|---|---|
| Rola zbioru | wyłącznie test modeli trenowanych na innych danych (bez podziału) |
| Pacjenci | 21 folderów → 18 po usunięciu duplikatów → **17 z ROI** (Pac12 odłożony) |
| ROI nerek | **34** (Pac10 P – ramka ręczna), format jak `chinese/preprocessed_roi_sdt` |
| Maski kamieni | wszystkie 34 ROI przejrzane: **15 z kamieniem** (21 obiektów, 2–395 mm³, mediana 10 mm³), **19 bez** |
| Statusy przeglądu | 15 `approved`, 15 `edited`, 4 `flagged`, 0 `pending` |
| Hard example | Pac5 (kontrast w fazie urograficznej, masa grzybicza) – raportować osobno |
| Trudny negatyw | Pac3 L (złóg, który nie jest kamieniem) |

## Co zrobiono, krok po kroku

### 1. DICOM → NIfTI w RAS (`preprocess_iczmp_orientation.py`)
- Surowe dane: `original_dicoms/PacN/` (seria DICOM, `stones_slices`, `info.txt`).
- Dla każdego pacjenta wybór jednej serii osiowej: najcieńsza, potem najmniej
  brakujących plików, potem kernel miękkotkankowy. Scouty pomijane.
- Slice'y sortowane po pozycji (`ImagePositionPatient`), więc indeks z rośnie
  **od stóp do głowy** niezależnie od FFS/HFS. W eksporcie ICZMP
  `InstanceNumber` idzie odwrotnie (od głowy).
- Wynik: `preprocessed_ras/PacN/PacN_image.nii.gz` w HU (int16).
- Brakujące pliki DICOM uzupełnione interpolacją liniową i zapisane w
  manifeście: Pac2 – 1, Pac12 – 362 z 1431, Pac14 – 99 z 1071.
- Sprawdzone: każdy wolumen zgodny pikselowo i pozycyjnie z DICOM-ami,
  przekroje czołowe (miednica na dole) i poprzeczne (wątroba po prawej).

### 2. Duplikaty
- Viewer `tools/view_dicom.py` + porównanie pikseli: trzy pary to te same
  badania (identyczne piksele, inna anonimizacja):
  **Pac1 = Pac3, Pac7 = Pac17, Pac9 = Pac14**.
- Zostają Pac3, Pac7, Pac14; Pac1, Pac17, Pac9 wykluczone, a ich oznaczenia
  i opisy dołączone do zostających.
- Duplikaty wykrywane po wspólnej serii DICOM (`series_fingerprints`).

### 3. Lista pacjentów (`build_iczmp_patients.py`)
- `patients.json`: 18 pacjentów w `split = test`, wykluczenia, zakresy slice'ów
  z kamieniami jako indeksy z w RAS.
- `descriptions.md`: pełne opisy `info.txt` z dołączonymi opisami duplikatów.
- **Numeracja slice'ów w `info.txt` nie jest jednolita**: Pac17 używa
  `InstanceNumber` (od głowy), Pac15, Pac16, Pac18–Pac21 – indeksu od stóp.
  Ustalone na maskach nerek i pęcherza (np. Pac16 „ujście moczowodu do
  pęcherza” trafia w pęcherz tylko przy numeracji od stóp). Możliwe
  przesunięcie o ±1 slice.

### 4. Decyzje dotyczące pojedynczych pacjentów
- **Pac14**: zamiast kostnej serii S#6 (szum HU 79) wymuszona miękkotkankowa
  S#4 (szum 18, jak w chinese; 99 brakujących slice'ów, najdłuższa luka
  0,6 mm). Zaakceptowany – kamień w prawej nerce.
- **Pac5**: zostaje jako hard example (pole `hard_example`).
- **Pac12**: odłożony – skrajna skolioza, TotalSegmentator nie znajduje nerek
  (także po obrocie wolumenu o ±90°), ręczne ROI obu nerek okazało się zbyt
  trudne. Do decyzji w przyszłości.

### 5. Segmentacja nerek – TotalSegmentator
- Lokalnie, środowisko `.venv-totalseg`: Python 3.12, TotalSegmentator 2.18.0,
  PyTorch 2.14.1+cu130 (RTX 5070). Wagi i pliki tymczasowe w `.cache/`
  (dysk C: pełny), statystyki użycia wyłączone.
- `run_totalseg_iczmp.py`: zadanie `total`, ~65–105 s na pacjenta,
  wyniki w `totalseg/PacN/`, objętości i ostrzeżenia w `totalseg/summary.json`.
- Przegląd w `tools/view_totalseg.py` (maski, ramki ROI, pasy kamieni):
  poprawne u wszystkich poza Pac10 P i Pac12.

### 6. ROI nerek jak w chinese (`preprocess_iczmp_roi.py`)
- Funkcje i parametry importowane z `preprocess_chinese_roi.py`: spacing
  (0.75, 0.75, 1.25) mm, CT liniowo z tłem −1024, margines (27, 27, 16)
  wokseli, nerka > 15 ml, maska nerki przez SDT w przestrzeni indeksów.
- Strona L/R z etykiety TotalSegmentatora. Ręczne ramki z
  `roi_overrides.json` mają pierwszeństwo – użyte dla **Pac10 P** (maska
  TotalSegmentatora 3,4 ml); ROI ręczne nie ma maski nerki.
- `--update --patient …` podmienia pojedynczych pacjentów w gotowym zbiorze
  i nie nadpisuje masek z narysowanymi kamieniami.
- Wynik: `preprocessed_roi/test/PacN_{L,R}_{img,mask}.npy`, `debug_nifti/`,
  `manifest.json` (z `annotated_stone_z` – lokalne zakresy slice'ów z
  kamieniem), `preprocessing_report.csv`.

### 7. Maski kamieni (`scripts/mask_editor.py`)
- Rysowane ręcznie według `MASKI_INSTRUKCJA.md` (notatki + opisy + oznaczone
  slice'y + automatycznie znalezieni kandydaci).
- Zasada: zaznaczony każdy kamień widoczny w ROI, także moczowodowy mieszczący
  się w ramce (Pac13 P, Pac15 P); kość, naczynia i kontrast – nie.
- Zapis sprawdzony: etykiety 0/1/2, manifest zgodny z plikami, kopie zapasowe
  oryginalnych masek w `masks_backup_sdt/`, nerka nigdzie nie wymazana.

ROI z kamieniem (liczba obiektów): Pac3 R (1), Pac5 R (3)⚠️, Pac7 R (1),
Pac8 L (1), Pac10 L (3), Pac10 R (2), Pac11 L (1), Pac13 R (1), Pac14 R (1),
Pac15 R (1), Pac18 L (1), Pac19 L (1), Pac20 L (2), Pac21 L (1), Pac21 R (1).

`flagged`: Pac3 L (trudny negatyw), Pac5 L (kontrast), Pac18 R (kamieni z
notatek nie widać), Pac20 R (kamień bardzo słabo widoczny, maska pusta).

## Otwarte sprawy

1. **Pac5 R** – maska ma 646 mm³ i najpewniej obejmuje kontrast w kielichach;
   opis mówi o dwóch zwapnieniach po ~5 mm. Zdecydować: same zwapnienia czy
   obecna maska.
2. **Pac10 L** – trzeci mały obiekt (5 wokseli, Z 53, X 105, Y 50): kamień czy
   przypadkowe pociągnięcie pędzla?
3. **Pac10 R** – drugi obiekt (Z 72–75, X 81, Y 90, maks. 1085 HU), a wg
   notatek w prawej nerce jest jeden kamień.
4. **Pac12** – wykluczyć na stałe albo spróbować ręcznych ROI.
5. **Kamienie moczowodów poza ROI nerek** (krok 4, odłożony): Pac2, Pac4,
   Pac6, Pac7, Pac8, Pac14, Pac16, Pac18 (niepewny). Pomysł: ręczne ROI
   stawiane kliknięciem w viewerze.
6. **Kopia zapasowa masek** – `*.npy` są ignorowane przez Git, maski istnieją
   tylko lokalnie.

## Narzędzia

| Skrypt | Do czego |
|---|---|
| `tools/view_dicom.py` | porównanie dwóch pacjentów (DICOM, piksele, nagłówki) |
| `tools/view_dicom_single.py` | przegląd jednego pacjenta (DICOM) |
| `tools/view_totalseg.py` | maski TotalSegmentatora, ramki ROI, ręczne ROI |
| `tools/view_nifti.py` | podgląd ROI z `debug_nifti/` (działa też z pustą maską) |
| `scripts/mask_editor.py` | rysowanie i przegląd masek kamieni |
