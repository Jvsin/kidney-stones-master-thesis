# Segmentacja kamieni nerkowych w obrazach CT

Repozytorium pracy magisterskiej dotyczącej zwiększania odporności modeli głębokiego
uczenia na zmienność obrazów tomografii komputerowej w zadaniu segmentacji kamieni
nerkowych.

## Struktura projektu

```
articles/                 artykuły źródłowe (PDF); numeracja „Art. 1–15” używana w kodzie i dokumentacji
datasets/                 dane lokalne – obrazy nie trafiają do Gita (patrz „Dane medyczne i Git”)
├── chinese/              zbiór Guangzhou (Art. 3): part1–5 (NIfTI), preprocessed_ras/,
│                         preprocessed_roi_sdt/ (ROI nerek używane w treningu), patient_splits.json
├── barlicki/             zbiór szpitalny – cały folder poza Gitem; etapy 00–06,
│                         zbiór dla modeli: 06_zbior_koncowy/
└── iczmp/                zbiór testowy ICZMP: DICOM, RAS, ROI nerek (bez masek kamieni)
docs/                     nauka_modeli.md (przebieg treningu), augmentacje.md (warianty A–D),
                          problemy_trening.md (lista problemów i decyzji)
figures/                  rysunki: przykłady zbiorów, normalizacja, augmentacje
preprocessing/            przygotowanie danych: orientacja RAS, TotalSegmentator, ROI nerek,
                          eksport zbioru Barlicki
src/
├── data/                 wczytywanie ROI, okno HU i normalizacja, datasety 3D i 2.5D
├── models/               3D Res U-Net, 2.5D U-Net3+
└── training/             pętla treningu, augmentacje (warianty B, C, D), funkcje straty,
                          inferencja na pełnym ROI, metryki
scripts/                  train.py, evaluate.py, edytor masek, wizualizacje, pomiar augmentacji
tools/                    podziały zbiorów, weryfikacja, przeglądarki DICOM / NIfTI / ROI
tests/                    testy (pytest)
runs/                     wyniki treningów: checkpointy, history.csv, config.json (poza Gitem)
models/                   pusty katalog (pozostałość; kod modeli jest w src/models/)
```

## Instalacja

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q tests
```

PyTorch z obsługą GPU trzeba zainstalować z indeksu PyTorch dla posiadanej wersji CUDA
(sam `requirements.txt` na Windows instaluje wersję tylko na CPU). Sam trening (bez narzędzi do
przygotowania danych): `requirements-train.txt` (z `comet_ml`). TotalSegmentator
działa w osobnym środowisku `.venv-totalseg` (`requirements-totalseg.txt`).

## Trening i ewaluacja modeli

```powershell
python scripts\train.py --model resunet3d --variant A        # 3D Res U-Net, bez augmentacji
python scripts\train.py --model unet3plus25d --variant C     # 2.5D U-Net3+, B + GIN/IPA
python scripts\evaluate.py --checkpoint runs\<bieg>\checkpoints\best_loss.pt --split val
python scripts\visualize_augmentations.py                    # rysunki augmentacji w figures/
```

Pierwsza seria (12 treningów: model 3D × warianty A–D × Chinese, potem Barlicki, potem zbiór łączony
Chinese + Barlicki budowany przez `tools/build_combined.py`; ewaluacja `best_loss`,
`best_dicef1` i `last` na teście własnym, teście drugiego zbioru i `test_extra`; logowanie i modele w Comet):
`python scripts\run_plan.py` – plan, przeniesienie danych i konfiguracja Comet w `docs/plan_nauki.md`; instalacja i uruchomienie na Linuksie (`scripts/setup_linux.sh`, `scripts/run_linux.sh`) w `docs/instalacja_linux.md`;
przeniesienie danych na pendrive i na komputer treningowy: `INSTRUKCJA_DANYCH.txt`.
Klucz API Comet tylko w nieśledzonym `.comet.config` (szablon: `comet.config.example`).

Warianty augmentacji: A – bez augmentacji, B – klasyczne, C – GIN + IPA (Art. 15),
D – BucketAugment (Art. 8). Opis, źródła i nasze adaptacje: `docs/augmentacje.md`;
przebieg treningu: `docs/nauka_modeli.md`; metryki i ich interpretacja: `docs/metryki.md`;
otwarte decyzje: `docs/problemy_trening.md`.

## Weryfikacja zbioru Chinese

Zainstaluj zależności w środowisku Python i uruchom:

```powershell
python -m pip install -r requirements.txt
python tools\verify_chinese.py > datasets\chinese\verification_report.txt
```

Skrypt wyszukuje pary `*_image.nii.gz` i `*_mask.nii.gz` w katalogu głównym
zbioru i w częściach `part*/` (bez podkatalogów, więc dane pochodne, takie jak
`preprocessed_*` i `debug_nifti`, są pomijane). Wypisuje dla każdego pacjenta wymiary, rozmiar woksela i liczebność
etykiet oraz porównuje geometrię obrazu i maski. Na końcu podaje rozkład rozmiarów
wokseli, listy masek pustych i pozbawionych każdej z etykiet oraz wykryte problemy.
domyślnie oczekuje 260 par; inną liczbę można podać przez `--expected-count`.
Porównanie z orientacyjnymi zakresami spacingu używa zaokrąglenia do liczby miejsc
po przecinku podanej dla danego zakresu (trzy dla XY, dwa dla Z).
Znaczenie etykiet wymaga potwierdzenia w dokumentacji zbioru; po potwierdzeniu można
wskazać etykietę kamienia opcją `--stone-label 1` lub `--stone-label 2`. Brak tej
etykiety nie dowodzi błędu bez niezależnej informacji o obecności kamieni.
Wynikowy raport jest lokalny i ignorowany przez Git.

## Podział zbioru Chinese

Stały podział 70% / 15% / 15% jest tworzony wyłącznie na poziomie pacjenta.
Stratyfikacja obejmuje brak kamienia oraz wielkość największego pojedynczego
kamienia, mierzoną jako objętość największej składowej 6-spójnej w masce (podział zostaje
6-spójny; metryki obiektowe w ewaluacji liczą kamienie 26-spójnie – `docs/problemy_trening.md`, N1):

- mały: $0 < V \leq 28\ \mathrm{mm}^3$
- średni: $28 < V \leq 315\ \mathrm{mm}^3$
- duży: $V > 315\ \mathrm{mm}^3$

```powershell
python tools\split_chinese.py
```

Manifest domyślnie zapisuje się jako
`datasets/chinese/patient_splits.json`. Zawiera osobno ścieżki obrazu i maski
dla każdego pacjenta, objętość największego kamienia i liczbę pacjentów w każdej
klasie wielkości w zbiorach train, validation i test. Ten sam `--seed` daje
identyczny podział, a obecność kamienia jest domyślnie rozpoznawana przez
etykietę 1. Objętość jest liczona na podstawie liczby wokseli składowej oraz
rzeczywistego spacingu obrazu w mm³.

Aktualny zbiór zawiera 51 pacjentów bez kamienia, 14 z największym kamieniem
małym, 40 średnim i 154 dużym. Podział zapisany dla `seed=42`:

| Zbiór | Pacjenci | Bez kamienia | Małe | Średnie | Duże |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 181 | 35 | 10 | 28 | 108 |
| Validation | 39 | 8 | 2 | 6 | 23 |
| Test | 39 | 8 | 2 | 6 | 23 |

Podział domyślnie wyklucza pacjenta `wd0218_ps`, ponieważ etykieta 1 oznacza
u niego całą nerkę zamiast kamienia. Pliki źródłowe pozostają nietknięte, ale
pacjent nie trafia do żadnego ze zbiorów. Dodatkowe wykluczenia można przekazać
przez powtarzaną opcję `--exclude-patient`.

## Viewer NIfTI

Pełny, oryginalny wolumen z maską można otworzyć podając ścieżkę do pliku
obrazu. Viewer automatycznie znajduje maskę o tej samej nazwie:

```powershell
python tools\view_nifti.py datasets\chinese\part1\wd0000_ps_image.nii.gz
```

Można również otworzyć pełny wolumen po ujednoliceniu orientacji RAS,
podmieniając część odpowiedzialną za split i katalog pacjenta:

```powershell
python tools\view_nifti.py datasets\chinese\preprocessed_ras\train\wd0000_ps\wd0000_ps_image.nii.gz
```

Zmienianie pacjenta wymaga zmiany:

- części `part1`/`part2`/... dla danych oryginalnych,
- splitu `train`/`val`/`test` dla danych po preprocessingu,
- identyfikatora pacjenta, np. `wd0000_ps`.

Do wyboru etykiety maski służy panel `Mask`, bez automatycznego założenia,
która etykieta oznacza kamień, a która nerki. Przekroje X/Y/Z zmienia się
suwakami albo kółkiem myszy nad odpowiednim widokiem. Można również podać
maskę jako pierwszy argument:

```powershell
python tools\view_nifti.py datasets\chinese\part1\wd0000_ps_mask.nii.gz --label 1
```

Jeżeli nazwy nie mają standardowych sufiksów `_image` i `_mask`, ścieżkę maski
można wskazać osobno przez `--mask`.

Debugowe ROI z `preprocessed_roi/debug_nifti` można wybierać bezpośrednio:

```powershell
python tools\view_nifti.py datasets\chinese\preprocessed_roi\debug_nifti --patient wd0000_ps --side L
```

Viewer domyślnie pokazuje etykietę 1 jako kamień, a etykietę 2 jako nerkę.
Widoki są skalowane zgodnie z rzeczywistym spacingiem w milimetrach.

Do szybkiego podglądu wyłącznie przekrojów Z służy:

```powershell
python tools\view_nifti_only_z.py datasets\chinese\preprocessed_roi\debug_nifti --patient wd0000_ps --side L
python tools\view_nifti_only_z.py datasets\chinese\preprocessed_roi\debug_nifti --patient wd0000_ps --side L --no-mask
```

Panel wyboru maski znajduje się poza obrazem. Można przełączać `Image only`,
`1 - stone` i `2 - kidney`.

Pełny obraz bez nakładki maski, ale wyłącznie w osi Z, można otworzyć przez:

```powershell
python tools\view_nifti_only_z.py datasets\chinese\part1\wd0000_ps_image.nii.gz --no-mask
```

Oryginalny `view_nifti.py` nie posiada opcji `--no-mask`, ponieważ jego
standardowe działanie wymaga pary obraz–maska.

## Ujednolicenie orientacji

Preprocessing tworzy osobną kopię danych zgodną z aktualnym podziałem:

```powershell
python preprocessing\preprocess_chinese_orientation.py
```

Dane zapisywane są w
`datasets/chinese/preprocessed_ras/train|val|test`.
Współrzędne świata i orientacja indeksów są zgodne z kanonicznym `RAS+`.
Indeksy osi X rosną w prawo, osi Y do przodu, a osi Z od stóp do głowy.

Obraz i maska przechodzą identyczne transformacje bez interpolacji danych.
Katalog wynikowy zawiera `manifest.json`, źródłową orientację, orientację
wyjściową, kształt i spacing dla każdego pacjenta.

Preprocessing dodatkowo wyklucza `wd0097_ps` i `wd0232_ps`, ponieważ obrazy i
maski tych pacjentów mają różną geometrię i nie można ich bezpiecznie zapisać
jako pary po reorientacji. Wykluczenia są zapisane w `manifest.json`.

### Zbiór ICZMP

Zbiór ICZMP zawiera surowe serie DICOM (`datasets/iczmp/original_dicoms/PacN/DICOM*`) bez masek.
Skrypt wybiera dla każdego pacjenta jedną serię osiową, składa ją w wolumen w HU
(`int16`) i zapisuje w kanonicznym `RAS+`:

```powershell
python preprocessing\preprocess_iczmp_orientation.py
```

Wyniki trafiają do `datasets/iczmp/preprocessed_ras/PacN/PacN_image.nii.gz`.
Slice'y są sortowane po pozycji wzdłuż normalnej (`ImagePositionPatient`), nie po
`InstanceNumber`, więc indeks osi Z rośnie od stóp do głowy niezależnie od
`PatientPosition` (FFS/HFS). W eksporcie ICZMP `InstanceNumber` maleje wraz z z,
czyli numeracja z viewera DICOM idzie od głowy do stóp. Numery slice'ów zapisane
w `info.txt` nie są jednolite: notatki Pac17 używają `InstanceNumber`, a pozostałe
indeksu liczonego od stóp (czyli z). Sprawdzono to na maskach nerek i pęcherza
z TotalSegmentatora; przeliczenie robi `build_iczmp_patients.py`.

Reguły wyboru serii: najmniejszy odstęp między slice'ami, następnie najmniej
brakujących plików, następnie kernel miękkotkankowy zamiast kostnego. Scouty i
serie poniżej 20 slice'ów są pomijane.

`manifest.json` zawiera dla każdego pacjenta m.in.:

- `z_index_to_instance_number` – `InstanceNumber` każdego slice'a wyjściowego,
  do tłumaczenia numeracji z viewera DICOM,
- `stone_slices` – pliki z `stones_slices` przypisane do indeksu Z po pozycji
  (działa także dla plików z innej serii tego samego badania),
- `interpolated_slices` – brakujące pliki uzupełnione interpolacją liniową
  sąsiednich slice'ów (Pac2: 1, Pac12: 362 z 1431),
- `same_acquisition_as` – pacjenci, którzy mają wspólną serię DICOM, czyli to samo badanie (Pac1 = Pac3,
  Pac7 = Pac17, Pac9 = Pac14); trzeba ich uwzględnić przed podziałem zbioru.

Do porównania surowych serii DICOM (np. podejrzanych duplikatów) służy:

```powershell
python tools\view_dicom.py datasets\iczmp\original_dicoms\Pac1 datasets\iczmp\original_dicoms\Pac3
```

Viewer wypisuje w terminalu porównanie nagłówków (różnice oznaczone `!`) i
liczbę slice'ów o identycznych pikselach, a w oknie pokazuje A, B i `|A - B|`.
B jest domyślnie dopasowywane do A po pozycji z; w trybie `index` można je
przesunąć suwakiem. Slice 0 to stopy, w tytule widać oryginalny `InstanceNumber`
(numeracja viewera DICOM). Serię wybiera się przez `--series-a`/`--series-b`,
a listę serii pokazuje `--list`. Slice'y zmienia kółko myszy lub strzałki.

Listę pacjentów ICZMP (tylko zbiór testowy, bez podziału) tworzy:

```powershell
python preprocessing\build_iczmp_patients.py
```

Duplikaty Pac1, Pac17 i Pac9 są wykluczone i scalone z Pac3, Pac7 i Pac14.
`datasets/iczmp/patients.json` zawiera 18 pacjentów w `split = test` oraz
slice'y z kamieniami jako zakresy indeksów Z w RAS (ze `stones_slices` i z
numerów zapisanych w `info.txt`). Pełne opisy, łącznie z opisami duplikatów,
trafiają do lokalnego `datasets/iczmp/descriptions.md`, ignorowanego przez Git.
Plan dalszych kroków (ROI, maski kamieni) jest w `datasets/iczmp/PLAN.md`.

ROI nerek ICZMP, z tymi samymi parametrami co w zbiorze chinese (funkcje są
importowane z `preprocess_chinese_roi.py`), tworzy:

```powershell
python preprocessing\preprocess_iczmp_roi.py
```

Maski nerek pochodzą z TotalSegmentatora (`datasets/iczmp/totalseg`), a strona
L/R z jego etykiet. Wynik trafia do `datasets/iczmp/preprocessed_roi/test` w
formacie `preprocessed_roi_sdt` (maska: nerka = 2, kamieni jeszcze nie ma), więc
można go otworzyć w `scripts\mask_editor.py --root datasets\iczmp\preprocessed_roi --split all`.
Każde ROI ma w manifeście `annotated_stone_z`, czyli lokalne zakresy z
z oznaczonymi kamieniami. Nerki poniżej 15 ml są pomijane z ostrzeżeniem, a
pacjenci z `DEFERRED_PATIENTS` (obecnie Pac12) nie są przetwarzani.

Pojedynczego pacjenta, bez porównania, można przeglądać w prostszym viewerze:

```powershell
python tools\view_dicom_single.py Pac5
```

Pacjenta, serię i okno HU wybiera się w oknie z list po prawej stronie.
Slice'y obecne w `stones_slices` mają czerwony tytuł. Bez argumentu viewer
otwiera pierwszego pacjenta, a `--series` wybiera serię na starcie.

Surowe foldery `original_dicoms/PacN` są ignorowane przez Git w całości, ponieważ część plików
DICOM nie ma rozszerzenia, a `info.txt` zawierają opisy badań.

## Resampling i ROI nerek

Na podstawie `preprocessed_ras/manifest.json` skrypt resampluje CT do spacingu
`(0.75, 0.75, 1.25)` mm i wycina maksymalnie dwie nerki na pacjenta:

```powershell
python preprocessing\preprocess_chinese_roi.py
```

Wynikowe `.npy` trafiają do `datasets/chinese/preprocessed_roi/train|val|test`.
Raport utraty wokseli kamienia jest zapisywany w `preprocessing_report.csv`,
lista ROI w `manifest.json`, a pierwsze pięć ROI także jako `.nii.gz` w
`debug_nifti/`.

Domyślnie CT jest resamplowany przez `nibabel.processing.resample_to_output`,
a maska metodą nearest-neighbor dokładnie do siatki i affine obrazu
przez `resample_from_to`. Opcjonalnie można sprawdzić liniową interpolację
osobnych masek binarnych kamienia i nerek z progiem 0.5:

```powershell
python preprocessing\preprocess_chinese_roi.py --output datasets\chinese\preprocessed_roi_soft --mask-mode soft-classwise
```

Trzeci tryb, Shape-Based Interpolation, liczy osobny Signed Distance Transform
dla nerek i kamienia. Kamień nakłada się jako ostatnia klasa, a małe składowe,
które znikłyby w progu SDT, są zachowywane przez fallback nearest-neighbor:

```powershell
python preprocessing\preprocess_chinese_roi.py --output datasets\chinese\preprocessed_roi_sdt --mask-mode sdt
```

Pełny zbiór SDT znajduje się w
`datasets/chinese/preprocessed_roi_sdt`. Flaga
`--exclude-cropped-stone-patients` jest domyślnie wyłączona; pacjenci z
uciętym kamieniem pozostają w raporcie i można ich jawnie odfiltrować.

Do szybkiego podglądu pojedynczego pacjenta można ograniczyć przebieg:

```powershell
python preprocessing\preprocess_chinese_roi.py --output datasets\chinese\preprocessed_roi_sdt_preview --mask-mode sdt --patient wd0002_ps
```

Wariant podglądowy zapisuje ROI `.npy` oraz debugowe `.nii.gz` dla wybranego
pacjenta.

Tryb SDT wykorzystuje `distance_transform_edt` z oryginalnym spacingiem
indeksowym. Dla każdej klasy wykorzystywany jest osobny Signed Distance
Transform, przeskalowany liniowo na dokładną siatkę resamplowanego CT.
Najpierw nakładana jest nerka (`2`), następnie kamień (`1`), dzięki czemu
kamień ma priorytet. Brakujące składowe kamienia uzupełnia fallback
nearest-neighbor.

Przed pełnym uruchomieniem sprawdzono pięć najmniejszych przypadków. SDT ze
`sampling=orig_spacing` średnio zachowywało 0,354 objętości kamienia, natomiast
wersja bez `sampling` 0,524. Zgodnie z regułą jakości przyjęto bezpieczniejszy
wariant indeksowy; wersję fizyczną można włączyć flagą `--sdt-physical-space`.

Więcej losowych ROI do walidacji można wygenerować bez ponownego przetwarzania
całego zbioru:

```powershell
python preprocessing\export_roi_debug_nifti.py --count-per-split 10 --seed 42 --workers 4
```

Skrypt wybiera po 10 pacjentów z kamieniem z każdego splitu, eksportuje obie
strony do `debug_nifti/` i zapisuje deterministyczną listę w
`selection_seed_<seed>.csv`.

Raport CSV zawiera średnie i maksymalne HU kamienia oraz procent wokseli
kamienia z `HU > 130` przed i po resamplingu.

## Zbiór Barlicki

Surowe badania TK (DICOM, JPEG Lossless – wymaga `pylibjpeg` i
`pylibjpeg-libjpeg`) i eksport opisów z RIS, bez masek. Cały folder
`datasets/barlicki/` jest ignorowany przez Git (dane pacjentów); postęp i
decyzje są w lokalnym `datasets/barlicki/PLAN.md`. Każdy etap zapisuje wynik do
osobnego, numerowanego folderu z `README.md` (układ:
`preprocessing/barlicki_paths.py`):

```
datasets/barlicki/
├── PLAN.md, PACJENCI_PODSUMOWANIE.md/.xlsx, PROBLEMY_PRZED_MASKAMI.md
├── 00_dane_zrodlowe/                 dicom_pacs/ (PACS), Excel szpitala, raport zgodności
├── 01_wybor_serii_natywnej/          jedna natywna seria na pacjenta + pacjenci.xlsx
├── 02_konwersja_nifti_ras/           NIfTI RAS, HU int16
├── 03_segmentacja_nerek_totalseg/    maski nerek TotalSegmentatora
├── 04_wycinanie_roi_nerek/           ROI nerek .npy (0,75×0,75×1,25 mm) + notatki do masek
├── podzial_wstepny/                  tymczasowy podział pacjentów
├── 05_maski_kamieni/                 kopia ROI z maskami kamieni + decyzje walidacji
└── 06_zbior_koncowy/                 podział + train/val/test dla modeli (main, scanner_lightspeed, test_extra)
```

```powershell
python preprocessing\build_barlicki_selection.py       # jedna natywna seria na pacjenta -> 01_wybor_serii_natywnej/
python tools\view_barlicki.py 105                       # ręczna walidacja: obraz, MIP, opis i liczba złogów
python preprocessing\preprocess_barlicki_orientation.py # NIfTI RAS (HU int16) -> 02_konwersja_nifti_ras/
python tools\split_barlicki.py                          # podzial_wstepny/patient_splits.json (tymczasowy)
.\.venv-totalseg\Scripts\python preprocessing\run_totalseg_barlicki.py --split test   # maski nerek -> 03_segmentacja_nerek_totalseg/
python tools\view_totalseg_barlicki.py 31             # maski nerek + ramki ROI kroku 4, ręczne ROI
python preprocessing\preprocess_barlicki_roi.py         # ROI nerek (jak chinese) -> 04_wycinanie_roi_nerek/unassigned
python tools\barlicki_roi_review.py                    # kandydaci na złogi vs opis -> review_summary.md, roi_notes.json
python tools\barlicki_patient_summary.py               # PACJENCI_PODSUMOWANIE.md/.xlsx, PROBLEMY_PRZED_MASKAMI.md
python preprocessing\export_barlicki_final.py --overwrite # 05 + decyzje -> 06_zbior_koncowy (podział + eksport + weryfikacja)
python tools\view_final_barlicki.py 105L                # podgląd 06: CT + nerka + maska kamieni (tylko odczyt)
python tools\view_roi_barlicki.py --review              # przegląd ROI (kandydaci, kontur nerki, MIP, opis)
```

- Seria: osiowa ORIGINAL/PRIMARY, bez kontrastu (pusty `ContrastBolusAgent`),
  filtr miękkotkankowy, najcieńsze warstwy.
- Wolumen jest składany tym samym kodem co ICZMP (z od stóp do głowy); krok
  warstw to mediana odstępów, bo pozycje w nagłówkach są zaokrąglone do 0,001 mm.
  Każdy wolumen jest porównywany z losowymi pikselami DICOM (różnica HU = 0).
- Podział według pacjenta, stratyfikacja wielkość złogu (z RIS) × tomograf:
  `main` 70/15/15 oraz `scanner_lightspeed` (trening na Revolution CT +
  Optima CT540, test na LightSpeed VCT). Pacjenci z serią natywną tylko 5 mm
  trafiają do `test_extra`, a z niepewnym opisem do `test`. Pacjent 134 jest
  wykluczony (`EXCLUDED_PATIENTS`), bo w jego serii nie ma nerek.

## Ścieżki w manifestach

Manifesty zbioru Chinese (`patient_splits.json`, `preprocessed_ras/manifest.json`,
`preprocessed_roi*/manifest.json`) zapisują ścieżki względem katalogu, w którym
leży dany manifest, zawsze z separatorem `/`. Dzięki temu repozytorium działa po
przeniesieniu na inny dysk lub system. Wspólne funkcje są w
`preprocessing/dataset_paths.py`; odczyt akceptuje też starsze ścieżki
bezwzględne i z `\`.

## Dane medyczne i Git

Zawartość katalogów danych jest ignorowana przez Git, z wyjątkiem plików `.gitkeep`
utrzymujących strukturę katalogów. Pliki DICOM (`.dcm`, `.dicom`) i NIfTI
(`.nii`, `.nii.gz`, również warianty dwplikowe `.hdr`/`.img` i ich wersje
skompresowane) są ignorowane w całym repozytorium, niezależnie od wielkości liter.

Samo rozszerzenie nie pozwala rozpoznać wszystkich danych medycznych: DICOM może
nie mieć rozszerzenia lub używać innego. Przed dodaniem jakichkolwiek danych,
metadanych lub wyników do repozytorium sprawdź, czy nie zawierają danych pacjentów
i czy można je udostępniać. Reguły `.gitignore` nie usuwają plików już śledzonych
przez Git.
