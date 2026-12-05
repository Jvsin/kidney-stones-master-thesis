# Plan: ROI nerek i maski kamieni dla zbioru ICZMP

Cel: przygotować ROI nerek (oraz moczowodów, jeśli tam są kamienie) z
`datasets/iczmp/preprocessed_ras` w tym samym formacie co
`datasets/chinese/preprocessed_roi_sdt`, a potem ręcznie stworzyć maski kamieni
w `scripts/mask_editor.py`. ICZMP służy **wyłącznie do testowania**
wytrenowanych modeli (wszyscy pacjenci w `split = test`).

Status: `[x]` zrobione, `[ ]` do zrobienia.

Podsumowanie tego, co już zrobiono, i otwarte sprawy: `PODSUMOWANIE.md`.

---

## Krok 0. Decyzje i lista pacjentów – `[x]`

- [x] Duplikaty (identyczne piksele, sprawdzone `tools/view_dicom.py`):
  zostają **Pac3, Pac7, Pac14**; wykluczone **Pac1, Pac17, Pac9**.
  Oznaczenia i opisy z wykluczonych są dołączone do zostających.
- [x] **Pac12** zostaje; 362 z 1431 slice'ów to interpolacja. Decyzja przy
  tworzeniu masek (wykluczyć / blokować interpolowane slice'y / zgrać ponownie).
- [x] Bez podziału train/val/test – cały zbiór to `test`.
- [x] **Pac5** zostaje jako *hard example* (kontrast, faza urograficzna,
  masa grzybicza ze zwapnieniami) – pole `hard_example` w `patients.json`,
  wyniki raportować osobno.
- [x] **Pac14** – seria wymuszona na miękkotkankową S#4 (FC18) zamiast kostnej
  S#6: szum HU 18 zamiast 79 (jak w chinese), 99 brakujących slice'ów
  interpolowanych, najdłuższa luka 0,6 mm. `SERIES_OVERRIDES` w
  `preprocess_iczmp_orientation.py`. Duplikaty wykrywane teraz po wspólnej
  serii DICOM (`series_fingerprints`), nie po identycznym wolumenie.

Wynik:

- `datasets/iczmp/patients.json` – lista pacjentów (18), wykluczenia,
  scalone slice'y z kamieniami jako indeksy Z w RAS (bez tekstu opisów).
- `datasets/iczmp/descriptions.md` – pełne opisy `info.txt` z dołączonymi
  opisami duplikatów i przeliczonymi zakresami slice'ów. Zawiera opisy
  badań – uważać przy commitowaniu (reguła w `.gitignore` jest wyłączona).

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

**Ręczne ROI** (gdy TotalSegmentator nie trafił nerki): w panelu „manual ROI”
wybrać stronę (`kidney_right` / `kidney_left`), przeciągnąć prostokąt wokół
nerki na przekroju **czołowym** i na **poprzecznym**, kliknąć **save ROI**.
Zakres nerki (bez marginesu) trafia do `datasets/iczmp/roi_overrides.json`
i zastępuje maskę TotalSegmentatora dla tej strony; ramka rysowana ciągłą
linią. W trybie ręcznym klik w te dwa widoki rysuje prostokąt (kursor
przesuwa się kółkiem albo klikiem w przekroju strzałkowym). „delete ROI”
usuwa ręczną ramkę danej strony.

- [x] Automatycznie (`totalseg/summary.json`): 16/18 bez ostrzeżeń
  (po zmianie serii Pac14: nerki 68,2 / 27,4 ml, bez ostrzeżeń).
- [x] Poprawka kroku 0: numery slice'ów w `info.txt` Pac15, Pac16,
  Pac18–Pac21 to indeks od stóp, nie `InstanceNumber` (potwierdzone maskami
  nerek/pęcherza; Pac17 zostaje `InstanceNumber`). `patients.json` przeliczony.
- [x] Przegląd wizualny (notatki: `NOTATKI ICZMP.txt`): ROI poprawne u
  wszystkich poza Pac10 (nerka P) i Pac12 (obie).
- [x] Pac14 – poprawiony zmianą serii (wyżej, krok 0), **zaakceptowany**:
  kamień w prawej nerce, na pewno w zbiorze. Kamień w moczowodzie
  P (z 225–370) poza ROI nerek → krok 4.
- [x] **Pac10, nerka P** – ręczne ROI w viewerze (krok 3).
- [~] **Pac12 – ODŁOŻONY** (decyzja 2026-12-05: oba ROI zepsute, wróci w
  przyszłości; `DEFERRED_PATIENTS` w `preprocess_iczmp_roi.py`). TotalSegmentator nie
  znajduje nerek także po obrocie wolumenu o ±90° (skrajna skolioza,
  kręgosłup przy prawym boku tułowia).
- Pac3, nerka L – złóg, który nie jest kamieniem → trudny przypadek
  negatywny (pusta maska, notatka przy ROI).
- Kamienie poza ROI nerek zgodne z opisami (moczowód / pęcherz → krok 4):
  Pac2, Pac4, Pac6, Pac7, Pac8, Pac16, Pac18 (niepewny, przy pęcherzu).

## Krok 3. ROI nerek jak w zbiorze chinese – `[x]`

```powershell
.venv\Scripts\python preprocessing\preprocess_iczmp_roi.py
```

- [x] 2026-12-05: **33 ROI** z 17 pacjentów (Pac12 odłożony), ~4 min.
  Wynik: `datasets/iczmp/preprocessed_roi/` – `test/PacN_{L,R}_img.npy`
  (int16, HU) i `_mask.npy` (uint8, nerka = 2, kamieni jeszcze brak),
  `debug_nifti/` (każde ROI jako `.nii.gz`), `manifest.json`,
  `preprocessing_report.csv`.
- Parametry wzięte wprost z `preprocess_chinese_roi.py` (import, nie kopia):
  spacing `(0.75, 0.75, 1.25)` mm, CT liniowo z tłem −1024, margines
  `(27, 27, 16)` wokseli, nerka > 15 ml, maska nerki przez SDT w przestrzeni
  indeksów (jak `preprocessed_roi_sdt`). Format plików i pól ROI identyczny
  → `mask_editor.py` wczytuje ROI bez zmian.
- Strona L/R z etykiety TotalSegmentatora; ręczne zakresy z
  `roi_overrides.json` mają pierwszeństwo (obecnie brak).
- Każde ROI ma `annotated_stone_z`: zakresy slice'ów z kamieniem przeliczone
  na lokalne z ROI. **Tylko oś z** – zakres pokrywający obie nerki jest
  wpisany do obu ROI (np. Pac3 L, choć kamień jest w P).
- [x] **Pac10 P** – ręczne ROI (2026-12-05, `roi_overrides.json`), podmienione
  przez `--update --patient Pac10` → **34 ROI**. Oba zakresy kamieni
  (z 197–246, 287–310) są w ROI. Ręczne ROI nie ma maski nerki (maska jest
  pusta). Dolna część ramki obejmuje talerz biodrowy i jelita, więc przy
  maskach sprawdzić, czy jasne piksele w lokalnym z 22–55 to kamień, czy kość.
- Kamienie poza ROI nerek (→ krok 4): Pac2, Pac4, Pac6, Pac7, Pac8, Pac14,
  Pac16, Pac18 (niepewny).

Podgląd pojedynczego ROI (obraz + maska nerki):

```powershell
python tools\view_nifti.py datasets\iczmp\preprocessed_roi\debug_nifti\Pac14_R_img.nii.gz
```

## Krok 4. ROI moczowodów (półautomatycznie) – `[ ]`

> **Do przemyślenia (decyzja odłożona):** zamiast automatycznego wyszukiwania
> kandydatów (poniżej) – ROI moczowodu stawiane ręcznie kliknięciem w
> kamień w `view_totalseg.py` (ramka typowego rozmiaru, zapis do
> `roi_overrides.json` z `roi_type: "ureter"`). Pacjentów jest 6–7 (Pac2,
> Pac4, Pac6, Pac7, Pac8, Pac16, ew. Pac14), więc ręcznie to kilka minut,
> bez fałszywych kandydatów (flebolity, zwapnienia naczyń). Mechanizm
> ręcznych ramek dla nerek już jest – można go rozszerzyć.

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

## Krok 6. Ręczne poprawki w edytorze – `[~]`

- [x] 2026-12-05: przejrzane wszystkie 34 ROI – 15 `approved`, 15 `edited`,
  4 `flagged`, 0 `pending`. Zapis sprawdzony: etykiety 0/1/2, kształty i
  manifest (`has_stone`, `stone_voxels_in_roi`) zgodne, kopie zapasowe dla
  wszystkich 15 edytowanych, nerka nigdzie nie wymazana.
- 15 ROI z kamieniem, 19 bez (w tym Pac3 L – trudny przypadek negatywny).
- [ ] Do potwierdzenia:
  - **Pac5 R** – 3 obiekty po 170–250 mm³ (razem 646 mm³), średnio 280–420 HU,
    otoczenie 130–210 HU (kontrast). Dwa zwapnienia po 5 mm z opisu to
    ~30–65 mm³ każde → maska prawdopodobnie obejmuje kontrast w kielichach.
  - **Pac10 L** – 3 obiekty: dwa oczekiwane (Z 48–55 i Z 44–45) + mały
    trzeci (5 wokseli, Z 53, X 105, Y 50, maks. 222 HU) – osobny kamień czy
    przypadkowe pociągnięcie pędzla?
  - **Pac10 R** – 2 obiekty: kamień Z 84–92 + obiekt Z 72–75, X 81, Y 90
    (maks. 1085 HU). Wg notatek 1 kamień w prawej nerce – drugi kamień?
  - Pac20 R (pusta, kamień słabo widoczny), Pac21 R (1 z 2), Pac18 R (pusta)
    – zgodnie z twoimi notatkami; zostają `flagged`/z notatką.
- Maski (`*.npy`) są ignorowane przez Git – zrobić kopię zapasową
  `datasets/iczmp/preprocessed_roi/` poza repo.

**Instrukcja per ROI (co i gdzie zaznaczyć): `MASKI_INSTRUKCJA.md`.**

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
