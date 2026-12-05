# Plan: ROI nerek i maski kamieni dla zbioru ICZMP

Cel: przygotować ROI nerek (oraz moczowodów, jeśli tam są kamienie) z
`datasets/iczmp/preprocessed_ras` w tym samym formacie co
`datasets/chinese/preprocessed_roi_sdt`, a potem ręcznie stworzyć maski kamieni
w `scripts/mask_editor.py`. ICZMP służy **wyłącznie do testowania**
wytrenowanych modeli (wszyscy pacjenci w `split = test`).

Status: `[x]` zrobione, `[ ]` do zrobienia.

---

## Krok 0. Decyzje i lista pacjentów – `[x]`

- [x] Duplikaty (identyczne piksele, sprawdzone `tools/view_dicom.py`):
  zostają **Pac3, Pac7, Pac14**; wykluczone **Pac1, Pac17, Pac9**.
  Oznaczenia i opisy z wykluczonych są dołączone do zostających.
- [x] **Pac12** zostaje; 362 z 1431 slice'ów to interpolacja. Decyzja przy
  tworzeniu masek (wykluczyć / blokować interpolowane slice'y / zgrać ponownie).
- [x] Bez podziału train/val/test – cały zbiór to `test`.

Wynik:

- `datasets/iczmp/patients.json` – lista pacjentów (18), wykluczenia,
  scalone slice'y z kamieniami jako indeksy Z w RAS (bez tekstu opisów).
- `datasets/iczmp/descriptions.md` – pełne opisy `info.txt` z dołączonymi
  opisami duplikatów i przeliczonymi zakresami slice'ów. **Plik lokalny,
  ignorowany przez Git** (opisy badań).

```powershell
python preprocessing\build_iczmp_patients.py
```

## Krok 1. Segmentacja nerek – TotalSegmentator – `[x]`

- [x] Instalacja (2026-12-05): `.venv-totalseg`, Python 3.12.10,
  TotalSegmentator 2.18.0, nnU-Net 2.8.1, PyTorch 2.14.1+cu130,
  torchvision 0.29.1+cu130 (RTX 5070, sm_120). Test na Pac5: `total`,
  ~100 s predykcji na GPU, maska na tej samej siatce RAS co obraz.
- [x] Wagi i konfiguracja w `.cache/totalsegmentator` (dysk C: jest pełny),
  statystyki użycia wyłączone (`send_usage_stats: false`).
- [x] Skrypt `preprocessing/run_totalseg_iczmp.py` (test na Pac5: 72 s).
- [x] Uruchomienie dla wszystkich 18 pacjentów (2026-12-05), 65–104 s na pacjenta.
  Ostrzeżenia: Pac10 (nerka P 9 ml), Pac12 (nerek brak), Pac14 (nerka L 18 ml).

Segmentacja 18 pacjentów (PowerShell, z katalogu repo):

```powershell
cd D:\kidney-stones-master-thesis
.\.venv-totalseg\Scripts\Activate.ps1          # aktywacja środowiska
python preprocessing\run_totalseg_iczmp.py     # wszyscy z patients.json
deactivate                                      # powrót do zwykłego terminala
```

Bez aktywacji (to samo, jedną komendą):

```powershell
.\.venv-totalseg\Scripts\python preprocessing\run_totalseg_iczmp.py
```

Gdyby PowerShell blokował `Activate.ps1` („running scripts is disabled”):
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` w tym samym oknie.

Opcje: `--patient Pac10 Pac12` (wybrani), `--overwrite` (policz od nowa).
Skrypt sam ustawia `TOTALSEG_HOME_DIR` i `TMP` na `.cache`, pomija gotowych
pacjentów (przerwany przebieg można wznowić) i zapisuje
`datasets/iczmp/totalseg/PacN/PacN_totalseg.nii.gz` oraz `summary.json`
(objętości nerek i ostrzeżenia do kroku 2).

Uruchamianie samego TotalSegmentatora ręcznie (PowerShell) – zmienne muszą
wskazywać na D:, bo domyślnie TotalSegmentator i pliki tymczasowe lądują na
pełnym C:

```powershell
$env:TOTALSEG_HOME_DIR = "D:\kidney-stones-master-thesis\.cache\totalsegmentator"
$env:TMP = "D:\kidney-stones-master-thesis\.cache\tmp"; $env:TEMP = $env:TMP
.venv-totalseg\Scripts\TotalSegmentator.exe -i datasets\iczmp\preprocessed_ras\Pac5\Pac5_image.nii.gz -o wynik.nii.gz --ml -ta total -d gpu
```

Etykiety w trybie `--ml`: `kidney_right = 2`, `kidney_left = 3`,
`urinary_bladder = 21` (pełna lista: `totalsegmentator.map_to_binary.class_map["total"]`).

Instalacja od zera (kolejność ma znaczenie: TotalSegmentator ściąga z PyPI
torch bez CUDA, więc torch/torchvision trzeba potem nadpisać wersją cu130):

```powershell
py -3.12 -m venv .venv-totalseg
$env:PIP_CACHE_DIR = "D:\kidney-stones-master-thesis\.cache\pip"
.venv-totalseg\Scripts\python -m pip install TotalSegmentator
.venv-totalseg\Scripts\python -m pip install "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --index-url https://download.pytorch.org/whl/cu130
```

Pierwotny plan:

- Lokalnie (zalecane, RTX 5070 8 GB): osobne środowisko `.venv-totalseg`
  z Pythonem 3.12 (projektowe `.venv` to 3.14) i PyTorch z CUDA ≥ 12.8.
- Zadanie `total` (pełne, nie `fast`) – poza `kidney_left`/`kidney_right` daje
  pęcherz i kości, potrzebne w kroku 4.
- Skrypt `run_totalseg_iczmp.py`: wejście
  `preprocessed_ras/PacN/PacN_image.nii.gz`, wyjście `datasets/iczmp/totalseg/PacN/`.
- Alternatywa: totalsegmentator.com, te same pliki NIfTI, zadanie `total`,
  bez `fast`, wynik do tego samego folderu.

## Krok 2. Kontrola masek nerek – `[~]`

```powershell
.venv\Scripts\python tools\view_totalseg.py Pac10
```

Viewer: trzy przekroje z maską (nerka P = magenta, L = cyjan), przerywane
ramki = ROI z kroku 3 (nerka + ~2 cm), pasy = slice'y z kamieniami
(czerwony `stones_slices`, pomarańczowy notatki z `info.txt`, szary niepewne).
Na dole lista zakresów z kamieniem **poza** ROI nerek. Klik = kursor,
kółko = slice w danym widoku, J/K = następny/poprzedni kamień.

- [x] Automatycznie (`totalseg/summary.json`): 15/18 bez ostrzeżeń.
- [x] Poprawka kroku 0: numery slice'ów w `info.txt` Pac15, Pac16,
  Pac18–Pac21 to indeks od stóp, nie `InstanceNumber` (potwierdzone maskami
  nerek/pęcherza; Pac17 zostaje `InstanceNumber`). `patients.json` przeliczony.
- [ ] Do obejrzenia i decyzji:
  - **Pac12** – TotalSegmentator nie znalazł nerek (silnie zdeformowana
    anatomia + 25% interpolowanych slice'ów). ROI ręcznie albo wykluczenie.
  - **Pac10** – deformacja kręgosłupa, nerka P 9 ml, kamienie (z 197–246)
    poza ROI, choć wg opisu są w nerkach → maska nerek prawdopodobnie błędna.
  - **Pac14** – kernel kostny (szum), nerka L 18 ml; kamienie z 225–370 poza
    ROI (Pac9: „to zwapnienia w naczyniach”, Pac14: „złóg w moczowodzie P”).
  - Pac5 – czy maska nerki P obejmuje całą masę grzybiczą.
- Kamienie poza ROI nerek zgodne z opisami (moczowód / pęcherz → krok 4):
  Pac2, Pac4, Pac6, Pac7, Pac8, Pac16, Pac18 (niepewny, przy pęcherzu).

## Krok 3. ROI nerek jak w zbiorze chinese – `[ ]`

- `preprocess_iczmp_roi.py` z parametrami `preprocess_chinese_roi.py`:
  spacing `(0.75, 0.75, 1.25)` mm, margines `(27, 27, 16)` wokseli
  (~2 cm), osobny ROI na nerkę, `*_img.npy` + `*_mask.npy` (nerka = `2`).
- Strona L/R z etykiety TotalSegmentatora.
- Format manifestu jak `preprocessed_roi_sdt` → `mask_editor.py` działa z
  `--root datasets\iczmp\preprocessed_roi --split all`.
- Raport: które slice'y z kamieniami (z `patients.json`) mieszczą się w ROI;
  pozostałe = kandydaci na kamienie w moczowodzie/pęcherzu.

## Krok 4. ROI moczowodów (półautomatycznie) – `[ ]`

Dotyczy wg opisów: Pac2, Pac4, Pac6, Pac7, Pac8, Pac13, Pac15, Pac16.

- Na slice'ach z kamieniem poza ROI nerek: obiekty > ~300 HU, poza kośćmi
  (maska TotalSegmentatora z marginesem) i poza ciałem → kandydaci.
- ROI wokół kandydata z tym samym spacingiem/marginesem, `roi_type: "ureter"`
  (możliwość osobnego włączania przy ewaluacji).
- Ręczna weryfikacja: flebolity i zwapnienia naczyń (opisy Pac6, Pac9/14,
  Pac17/7, Pac18).
- Zmiana w edytorze: klucz ROI musi uwzględniać typ (dziś pacjent + strona).

## Krok 5. Wstępne maski kamieni – `[ ]`

- Wariant A: próg HU w ROI, tylko na slice'ach z kamieniem ±2, bez drobnicy.
- Wariant B: predykcje segmentatora 3D z chinese jako punkt startu
  (trzeba wskazać plik modelu).
- Szkic jako etykieta `1`; edytor robi backup przed pierwszą zmianą.
- Tu decyzja o Pac12.

## Krok 6. Ręczne poprawki w edytorze – `[ ]`

```powershell
.venv\Scripts\python scripts\mask_editor.py --root datasets\iczmp\preprocessed_roi --split all --sort suspicious
```

Statusy `approved` / `edited` / `flagged`, log `manual_edits_log.csv`,
skróty `J`, `W`, Smart Seed, Ctrl+Z. Pomocniczo `descriptions.md` i
`tools/view_dicom_single.py`.

## Krok 7. Zamknięcie – `[ ]`

- `mask_editor.py --summary` – wszystkie ROI mają status.
- Raport: liczba kamieni, objętości, nerka vs moczowód, porównanie z opisami.
- README + commit (skrypty, manifesty, raporty; `.npy` i opisy są ignorowane).

---

## Przydatne komendy

```powershell
python tools\view_dicom_single.py Pac5                      # jeden pacjent, DICOM
python tools\view_dicom.py datasets\iczmp\original_dicoms\Pac1 datasets\iczmp\original_dicoms\Pac3   # porównanie
python tools\view_nifti_only_z.py datasets\iczmp\preprocessed_ras\Pac5\Pac5_image.nii.gz --no-mask
```

W RAS indeks Z rośnie od stóp do głowy. Numery slice'ów w `info.txt` nie są
jednolite: Pac17 = `InstanceNumber` (od głowy), Pac15, Pac16, Pac18–Pac21 =
indeks od stóp (= z). Przeliczone zakresy są w `patients.json` (`slice_notes`).
Mapowanie z ↔ `InstanceNumber`: `preprocessed_ras/manifest.json`.
