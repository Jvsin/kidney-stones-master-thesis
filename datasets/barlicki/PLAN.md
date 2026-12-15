# Barlicki – przygotowanie zbioru do nauki

Cel: z 210 badań TK ze szpitala im. Barlickiego zrobić zbiór w tym samym
formacie co `datasets/chinese/preprocessed_roi_sdt` (ROI nerek, spacing
0,75 × 0,75 × 1,25 mm, maska: kamień = 1, nerka = 2), z podziałem
train/val/test według pacjenta.

Różnica względem zbioru chinese: **Barlicki nie ma masek**, więc droga jest
taka jak w ICZMP (DICOM → RAS → TotalSegmentator → ROI → maski kamieni
półautomatycznie + ręczna korekta).

Status: `[x]` zrobione, `[~]` w toku, `[ ]` do zrobienia.
Każdy etap zapisuje wynik (kopię danych po danej czynności) do osobnego,
numerowanego folderu nazwanego tą czynnością, z `README.md` – czego etap
dotyczył i co zrobiono. Wcześniejsze etapy nie są zmieniane. Układ folderów w
kodzie: `preprocessing/barlicki_paths.py` (wszystkie skrypty biorą ścieżki
stamtąd). Uporządkowane 2026-12-11 (dawne nazwy w nawiasach).

> **Dane pacjentów** – cały `datasets/barlicki/` jest w `.gitignore` (od
> 2026-12-11; wcześniej część plików, w tym Excel szpitala, trafiła do gita).

W katalogu głównym tylko:

- `PLAN.md` – ten plik (plan, decyzje, log kroków),
- `PACJENCI_PODSUMOWANIE.md` / `.xlsx` – każdy pacjent: status w zbiorze, nerka
  prawa i lewa (ROI, co mówi opis, złogi z opisu, kandydaci w obrazie, priorytet
  przeglądu, status maski), uwagi,
- `PROBLEMY_PRZED_MASKAMI.md` – konkretne problemy do sprawdzenia przy maskach,
  wg pacjenta i priorytetu, z opisem i czynnością do wykonania.

Oba podsumowania generuje `python tools\barlicki_patient_summary.py` (po
`tools\barlicki_roi_review.py`); uruchamiać ponownie po każdej zmianie.

| Etap | Folder | Skrypt |
|---|---|---|
| 00. dane źródłowe (PACS, Excel szpitala, raport zgodności) | `00_dane_zrodlowe/` (`original/` → `dicom_pacs/`) | – |
| 01. wybór serii natywnej (krok 0) | `01_wybor_serii_natywnej/` (`wlasciwe_skany/` + `pacjenci.xlsx`) | `preprocessing/build_barlicki_selection.py` |
| 02. NIfTI w RAS (krok 1) | `02_konwersja_nifti_ras/` (`preprocessed_ras/`) | `preprocessing/preprocess_barlicki_orientation.py` |
| podział pacjentów – tymczasowy (krok 2) | `podzial_wstepny/patient_splits.json` | `tools/split_barlicki.py` |
| 03. maski nerek (krok 3) | `03_segmentacja_nerek_totalseg/` (`totalseg/`) | `preprocessing/run_totalseg_barlicki.py` |
| 04. resampling + ROI nerek (krok 4, 5.1) | `04_wycinanie_roi_nerek/` (`preprocessed_roi/`) | `preprocessing/preprocess_barlicki_roi.py`, `tools/barlicki_roi_review.py` |
| 05. maski kamieni (krok 5) | `05_maski_kamieni/` – kopia ROI z 04 + maski | `preprocessing/propose_barlicki_stone_masks.py`, `scripts/mask_editor.py` |
| 06. ostateczny podział i zbiór dla modeli (kroki 6–7) | `06_zbior_koncowy/` | `tools/split_barlicki.py`, `preprocessing/export_barlicki_final.py` |

---

## Pacjenci szczególni – PAMIĘTAĆ

Decyzja 2026-12-10: poniżsi pacjenci **na razie zostają w zbiorze bez zmian**
(poza grupami, o których zdecydowano osobno). Wrócić do tej listy przy ROI
(krok 4), maskach (krok 5), ostatecznym podziale (krok 6) i przy analizie
wyników – błędy modelu u tych pacjentów mogą wynikać z danych.

| Pacjent | Co jest nie tak | Status |
|---|---|---|
| 31 | skan klatki + górnej części brzucha; **dolne bieguny obu nerek ucięte** dolną granicą skanu, a opis wymienia złogi w kielichach dolnych (P 4 mm, L do 10 mm) | zostaje; przy masce sprawdzić, czy złogi są w obrazie |
| 13 | prawa nerka mała (68 ml) z cewnikiem, silna skolioza | zostaje; maska nerek poprawna |
| 152 | **jedyna nerka prawa** (lewej brak) – tylko jedno ROI; TotalSegmentator dał fałszywy fragment L 0,4 ml (odpada przy progu 15 ml) | zostaje |
| 109 | obie nerki małe, marskie (~18 ml), ze zwapnieniami i uwapnionymi torbielami; Excel podaje „największy złóg 50 mm” – to długość nerki | zostaje; niepewny (w `test`) |
| 51 | **złóg w moczowodzie prawym** (7×6×9 mm) – flaga Excela = 0; ROI nerek go nie obejmie | zostaje; decyzja przy ROI |
| 119 | **złóg w pęcherzu** (7×5 mm w skrzepie) – flaga Excela = 0; poza ROI nerek | zostaje; decyzja przy ROI |
| 130, 159, 176, 191, 194, 205 | seria natywna tylko 5 mm | `test_extra` |
| 12, 27, 35, 47, 61, 64, 109, 144, 152, 163, 175 | opis niepewny: złóg czy zwapnienie | `test` (main), `held_out` (scanner) |
| 49 | **stan po nefrektomii prawej** – tylko nerka L (271 ml) | zostaje; jedno ROI |
| 189 | **prawa nerka usunięta** – tylko nerka L (151 ml) | zostaje; jedno ROI |
| 29 | obie nerki powiększone (P 394, L 445 ml; opis: NP 145 mm, NL 133 mm, poszerzone miedniczki), złogi do 36 mm | zostaje; duże ROI |
| 134 | wybrana seria natywna („STD-1.25”, tylko ostry filtr `LUNG`, 270 mm) obejmuje **tylko klatkę piersiową – nerek nie ma w obrazie**; TotalSegmentator nic nie znalazł | **WYKLUCZONY z każdego zbioru** (decyzja 2026-12-11; `EXCLUDED_PATIENTS` w `tools/split_barlicki.py`) |
| 11 | prawa nerka mała (23 ml), zepchnięta przez dużą strukturę po stronie prawej; opis jej nie wymienia | zostaje; ROI P sprawdzone w kroku 4 (nerka w ramce, widoczne złogi) |
| 91 | seria 0,625 mm z małym polem widzenia (piksel 0,51 mm): **prawa nerka dochodzi do brzegu pola skanu** (1 woksel), bok nerki może być minimalnie ucięty; w ROI P 6% wokseli −3024 HU, w L 1,7% | zostaje; przy masce sprawdzić boczną krawędź nerki P |
| 92 | prawa nerka blisko granicy skanu w osi Z (margines ROI 10 zamiast 16 warstw) | zostaje; nerka w całości |
| 207 | 0,5% wokseli ROI L spoza pola skanu (−3024 HU) | zostaje |
| 34 | lewa nerka mała, marska (22 ml; opis 60×30×25 mm) | zostaje |
| 79 | opis: „nerka prawa … złóg 13×10 mm w dolnym kielichu”, a w obrazie złóg ~11 mm (1532 HU) w dolnym biegunie **lewej** nerki, w prawej brak; orientacja sprawdzona (wątroba) | zostaje; **pomyłka strony w opisie – opis stosujemy do nerki lewej** (decyzja 2026-12-11, `REPORT_SIDE_SWAPPED` w `tools/barlicki_roi_review.py`) |
| 78, 81, 128 | złóg w moczowodzie (78: środkowa część P; 81: L, 4–5 cm od miedniczki; 128: L, 4 cm od pęcherza) – poza ROI nerek; flagi Excela = 0 | zostają; `stones_outside_kidney_rois` w manifeście ROI |
| 13 | w prawej nerce cewnik (~4000 mm³, 2000 HU) – przy maskach nie oznaczać jako kamień | zostaje |
| 75 | Excel: wiek −63 (DICOM: 36 l.) | tylko metadane |
| 112, 208 | data badania DICOM ≠ Excel o 1 dzień | tylko metadane |
| 118, 204 | brak płci w DICOM i w Excelu | tylko metadane |
| 70, 89, 193 | pozycje warstw zaokrąglone (krok 2,499 zamiast 2,5 mm) | naprawione w kroku 1 (mediana kroku) |
| 8 | `InstanceNumber` rośnie od stóp do głowy (u reszty odwrotnie) | obsłużone (sortowanie po pozycji) |
| 28, 30, 40, 140, 143, 146, 167, 183, 199 | brak obrazów CT po pobraniu | poza zbiorem (201 pacjentów) |

Uzupełniać tabelę, gdy pojawi się kolejny przypadek (np. ostrzeżenia
TotalSegmentatora dla pozostałych pacjentów).

## Krok 0. Wybór serii i walidacja – `[x]`

- Raport zgodności DICOM ↔ Excel: `00_dane_zrodlowe/raport_zgodnosci_barlicki.md`.
- 210 folderów, 9 bez obrazów CT (28, 30, 40, 140, 143, 146, 167, 183, 199) →
  **201 pacjentów** z serią natywną w `01_wybor_serii_natywnej/` (twarde dowiązania).
- Opis każdego pacjenta: `01_wybor_serii_natywnej/Kamica_nerkowa_N/opis.txt`, tabela
  `01_wybor_serii_natywnej/pacjenci.xlsx` / `.csv`, kolumny opisane w jego `README.md`.
- Ręczna walidacja w `tools/view_barlicki.py` (oceny w `walidacja.csv`):
  przejrzani pacjenci zgodni z opisem (2026-12-10).
- DICOM-y są skompresowane bezstratnie (JPEG Lossless) – potrzebne
  `pylibjpeg` + `pylibjpeg-libjpeg` (są w `requirements.txt`).

## Krok 1. NIfTI w RAS – `[x]`

```powershell
python preprocessing\preprocess_barlicki_orientation.py            # wszyscy, 6 procesów
python preprocessing\preprocess_barlicki_orientation.py --patient 5 180 --overwrite
```

- Wynik: `02_konwersja_nifti_ras/Kamica_nerkowa_N/Kamica_nerkowa_N_image.nii.gz`
  (HU, `int16`) i `02_konwersja_nifti_ras/manifest.json`.
- Ten sam kod co ICZMP (`build_volume`, `reorient_volume` z
  `preprocess_iczmp_orientation.py`): slice'y sortowane po pozycji wzdłuż
  normalnej, **indeks z rośnie od stóp do głowy** niezależnie od
  `PatientPosition`.
- Niezależna kontrola każdego pacjenta: 3 pliki DICOM (pierwszy, środkowy,
  ostatni wg `InstanceNumber`) × 200 losowych pikseli przeliczonych z
  współrzędnych pacjenta (LPS) przez affine NIfTI na indeksy wokseli – HU
  muszą być identyczne (`dicom_check` w manifeście).
- Kontrola wizualna (Kamica_nerkowa_180): wątroba po stronie +x (prawa
  pacjenta), pęcherz na dole, przód u góry przekroju poprzecznego.
- Wartości poza polem skanu (narożniki) to −3024 HU (GE) – do uwzględnienia
  przy normalizacji (okno HU i tak je obcina).

**Wynik (2026-12-10): 201/201 pacjentów, 0 błędów, 358 s (6 procesów), 13 GB.**

| | |
|---|---|
| Orientacja źródłowa | LPS: 201 |
| `PatientPosition` | FFS: 146, HFS: 55 – oba dają z od stóp do głowy (sortowanie po pozycji) |
| `InstanceNumber` | rośnie od głowy do stóp u 200, od stóp do głowy u 1 (Kamica_nerkowa_8) – mapowanie w `z_index_to_instance_number` |
| Odstęp warstw (z) | 0,625 mm: 7, 1,25 mm: 14, 2,5 mm: 174, 5 mm: 6 |
| Interpolowane warstwy | 0 (wszystkie serie kompletne) |
| Kontrola z DICOM | 120 600 pikseli, różnica HU = 0 |
| Zakres HU | −3024 … 3071 |

Poprawka: u Kamica_nerkowa_70, 89, 193 pozycje w nagłówkach są zaokrąglone do
0,001 mm, więc najmniejszy odstęp wychodził 2,499 mm zamiast 2,5 mm i siatka
rozjeżdżała się o 0,18 mm (kod ICZMP ich nie przyjmował). Krok liczony jest
teraz jako **mediana** odstępów (`MedianStepSeries`); kontrola siatki i
kontrola pikseli z DICOM bez zmian. Kod ICZMP nie został zmieniony.


## Krok 2. Podział pacjentów – `[~]` TYMCZASOWY

> **Decyzja 2026-12-10:** ten podział jest tymczasowy. Stratyfikuje według
> wielkości złogu z Excela, a pomija stan nerek (jednostronna / obustronna
> kamica → ile nerek bez kamienia trafia do splitu). Strony kamienia nie da
> się wiarygodnie ustalić z opisu (flagi Excela: 52 obustronne, heurystyka
> na zdaniach: 28, u 40 pacjentów nieustalona), a TotalSegmentator
> segmentuje tylko nerki. Ostateczny podział – krok 6, po maskach kamieni,
> jak w chinese (tam podział liczono z gotowych masek). Obecny służy tylko
> do kolejności pracy (TotalSegmentator najpierw dla `test`).

```powershell
python tools\split_barlicki.py            # seed 42 -> podzial_wstepny/patient_splits.json
```

- Podział **według pacjenta** (201 unikalnych PatientID; eksport szpitala
  wybrał jedno badanie na pacjenta). Stratyfikacja: przedział wielkości
  największego złogu z Excela × model tomografu, ta sama metoda przydziału co
  `tools/split_chinese.py`. Maski jeszcze nie istnieją, więc wielkość z Excela
  zamiast objętości z maski.
- Każdy wpis w `patient_splits.json` ma ścieżkę obrazu (względem pliku),
  aparat, klasę wielkości, spacing, kernel, kontrast, listę wybrane/rezerwa
  i powód przydziału (`uncertain`, `reason`).

**Grupy specjalne (decyzje z 2026-12-10):**

- **Wykluczony z każdego zbioru: 134** – w wybranej serii nie ma nerek
  (decyzja 2026-12-11, lista `excluded_patients` w `patient_splits.json`).
  Podział obejmuje więc **200 pacjentów**.
- `test_extra` – nigdy w treningu, można oceniać osobno:
  seria natywna tylko 5 mm – **130, 159, 176, 191, 194, 205**. Wszyscy
  z LightSpeed VCT.
- Opis niepewny („złóg lub zwapnienie”) – na razie w `test`:
  **12, 27, 35, 47, 61, 64, 109, 144, 152, 163, 175** (powody w
  `UNCERTAIN_PATIENTS` w `tools/split_barlicki.py`).

**(a) `main` – 70/15/15**

| Split | Pacjenci | < 5 mm | 5–9 mm | 10–19 mm | ≥ 20 mm / odlew. | Revolution | Optima | LightSpeed | niepewni |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 136 | 42 | 49 | 31 | 14 | 61 | 39 | 36 | 0 |
| val | 29 | 9 | 11 | 6 | 3 | 14 | 8 | 7 | 0 |
| test | 29 | 10 | 10 | 7 | 2 | 12 | 8 | 9 | 11 |
| test_extra | 6 | 1 | 2 | 3 | 0 | 0 | 0 | 6 | 0 |

Test (29): 8, 12\*, 13, 27\*, 31, 35\*, 47\*, 51, 55, 60, 61\*, 64\*, 66, 73,
79, 103, 105, 109\*, 114, 117, 144\*, 152\*, 158, 163\*, 170, 175\*, 192,
196, 208 (\* = niepewny).

> Uwaga: 11 z 29 pacjentów testu (38%) to przypadki niepewne. Po maskach
> warto zdecydować, które z nich są pewnymi kamieniami, a które trudnymi
> negatywami, i raportować wyniki także osobno dla 18 pewnych.

**(b) `scanner_lightspeed` – odporność na inny aparat**

Train/val 85/15 tylko z Revolution CT + Optima CT540 (2018–2025), test =
wszyscy z LightSpeed VCT (2010–2018, starsza generacja).

| Split | Pacjenci | < 5 mm | 5–9 mm | 10–19 mm | ≥ 20 mm / odlew. | Revolution | Optima | LightSpeed | niepewni |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 113 | 40 | 39 | 24 | 10 | 68 | 45 | 0 | 0 |
| val | 20 | 7 | 7 | 4 | 2 | 12 | 8 | 0 | 0 |
| test | 52 | 10 | 19 | 16 | 7 | 0 | 0 | 52 | 2 |
| test_extra | 6 | 1 | 2 | 3 | 0 | 0 | 0 | 6 | 0 |
| held_out | 9 | 4 | 5 | 0 | 0 | 7 | 2 | 0 | 9 |

- `held_out` – niepewni z Revolution / Optima: nie mogą być w treningu, a test
  tego schematu to wyłącznie LightSpeed, więc nie są używani
  (12, 27, 35, 47, 61, 64, 144, 152, 175).
- Aparat jest powiązany z latami i rodzajem badania (LightSpeed: 52/59 badań
  z kontrastem, Optima: 50/55 bez) – w pracy trzeba to opisać jako
  zmienność „aparat + epoka + protokół”, nie sam aparat. Używamy zawsze
  serii natywnej, więc kontrast w obrazie nie występuje.

## Krok 3. TotalSegmentator – `[x]`

```powershell
.\.venv-totalseg\Scripts\python preprocessing\run_totalseg_barlicki.py --split test   # najpierw test (main)
.\.venv-totalseg\Scripts\python preprocessing\run_totalseg_barlicki.py                # pozostali
```

- Wejście: `02_konwersja_nifti_ras/manifest.json`; wynik:
  `03_segmentacja_nerek_totalseg/Kamica_nerkowa_N/Kamica_nerkowa_N_totalseg.nii.gz` (ta sama siatka
  RAS co obraz) i `03_segmentacja_nerek_totalseg/summary.json` (objętości nerek i pęcherza,
  ostrzeżenia, gdy nerki brak albo ma < 20 ml lub > 400 ml).
- Etykiety (`--ml`, zadanie `total`): nerka prawa = 2, lewa = 3, pęcherz = 21.
- Przerwany przebieg można wznowić – gotowi pacjenci są pomijani.
- Test: Kamica_nerkowa_180 – 150 s, nerka P 315 ml, L 249 ml, maska zgodna
  z obrazem (prawa nerka po stronie wątroby).
- 2026-12-10: uruchomiony dla tymczasowego `test` (29 pacjentów) –
**29/29 gotowe, 40 min (62–101 s / pacjent)**, + Kamica_nerkowa_180 z testu.
  Objętość nerki: mediana P 147 ml, L 138 ml. Wszystkie maski przejrzane na
  przekroju czołowym (nerka P po stronie wątroby).
  Ostrzeżenia i rzeczy do sprawdzenia w kroku 4:
  - **152** – nerka L 0,4 ml: opis „kamica jedynej nerki prawej” – lewej nerki
    nie ma, fragment 0,4 ml odpadnie przy progu 15 ml z ROI. Pacjent ma więc
    tylko jedno ROI.
  - **109** – obie nerki ~18 ml (próg ostrzeżenia 20 ml): opis „nerki małe,
    marskie” – segmentacja wiarygodna, powyżej progu ROI 15 ml.
  - **31** – SPRAWDZONE: skan klatki piersiowej z górną częścią brzucha, **dolne
    bieguny obu nerek są ucięte** dolną granicą skanu (ROI P od z = 0). Opis
    wymienia złogi w kielichach dolnych (P 4 mm, L do 10 mm) – mogą być
    częściowo poza obrazem. Decyzja: wykluczyć albo `test_extra`
    (niekompletna nerka) – do ustalenia.
  - **13** – SPRAWDZONE: prawa nerka mała z cewnikiem (opis: „nerka prawa z
    cewnikiem”), silna skolioza; maska poprawna, asymetria prawdziwa.

Przegląd masek i ramek ROI (ROI jak w kroku 4: największa spójna część
nerki, nerki ≤ 15 ml bez ROI; ręczne ROI → `03_segmentacja_nerek_totalseg/roi_overrides.json`):

```powershell
python tools\view_totalseg_barlicki.py 31
```

- Pęcherz 0 ml u 46 pacjentów – poza zakresem skanu, bez znaczenia.
- 2026-12-10/11: pozostałych 171 – **201/201 masek**, ok. 80 s / pacjent
  (~4 h). Objętość nerki: mediana P 156 ml, L 152 ml.
- Ostrzeżenia (6) i dodatkowe sprawdzenia – wszystkie wyjaśnione, opis w
  tabeli „Pacjenci szczególni”:
  - 49, 189 – stan po nefrektomii prawej (brak maski P poprawny),
  - 152 – jedyna nerka prawa, 109 – małe marskie nerki (znane),
  - 29 – obie nerki powiększone (L 445 ml), opis to potwierdza,
  - 134 – **wybrana seria to sama klatka piersiowa – nerek nie ma w obrazie**,
  - nerki < 40 ml bez ostrzeżenia: 11 (P 23 ml), 34 (L 22 ml).
- Automatyczna kontrola ucięcia (nerka dotyka z = 0 lub z = max): żadna
  maska nie dotyka krawędzi. U 31 dolne bieguny kończą się tuż nad dolną
  granicą skanu – ucięcie widać tylko w obrazie.
- Łącznie 4,6 h (mediana 81 s / pacjent). **ROI do wycięcia w kroku 4: 397**
  (197 pacjentów × 2 nerki + 49, 152, 189 po jednej; 134 wykluczony).
- Pełne podsumowanie kroku i opis zawartości folderu:
  **`03_segmentacja_nerek_totalseg/README.md`**.

## Krok 4. Resampling i ROI nerek – `[x]`

```powershell
python preprocessing\preprocess_barlicki_roi.py                         # wszyscy, 4 procesy
python preprocessing\preprocess_barlicki_roi.py --update --patient 11   # po ręcznym ROI
```

- Ten sam kod i parametry co chinese (`preprocessed_roi_sdt`) i ICZMP
  (funkcje z `preprocess_chinese_roi.py` i `preprocess_iczmp_roi.py`):
  spacing **(0,75; 0,75; 1,25) mm**, CT interpolacja liniowa (tło −1024),
  maska nerki przez SDT w przestrzeni indeksów, ROI = ramka największej
  spójnej części nerki + margines **(27, 27, 16) wokseli** (~2 cm),
  nerki ≤ 15 ml bez ROI. Strona z etykiet TotalSegmentatora (2 = P, 3 = L).
- Wynik w `04_wycinanie_roi_nerek/`:
  - `unassigned/Kamica_nerkowa_N_{R,L}_img.npy` (HU, `int16`) i `_mask.npy`
    (`uint8`: 2 = nerka, kamieni jeszcze brak), osie X, Y, Z jak w chinese – 2,8 GB,
  - `debug_nifti/` – te same ROI jako NIfTI z poprawnym affine (1,5 GB),
  - `manifest.json` (format chinese; `split = "unassigned"`), `preprocessing_report.csv`.
- **Wszystkie ROI w `unassigned/`** – podział jest tymczasowy (krok 6), a
  ścieżki plików i klucze przeglądu w `mask_editor` nie mogą od niego
  zależeć. Podział nałoży się w kroku 6 w manifeście treningowym.
  `scripts/mask_editor.py --root datasets\barlicki\04_wycinanie_roi_nerek --split all`
  (do podsumowania `--summary` dodano wiersz `unassigned` w
  `scripts/mask_editor_io.py`; testy repozytorium: 110 passed).

**Wynik (2026-12-11): 200 pacjentów, 397 ROI, 0 błędów, 21 min.**

| | |
|---|---|
| Pominięci | 134 (wykluczony) |
| Pacjenci z jednym ROI | 49, 189 (L – nefrektomia P), 152 (P – jedyna nerka; fragment L 0,3 ml odrzucony) |
| Rozmiar ROI (X × Y × Z) | min 96 × 96 × 72, mediana 144 × 146 × 116, max 194 × 210 × 158 (chinese: mediana 152 × 148 × 115) |
| ROI > 192 w XY | 4 (do przycięcia w 2.5D jak w chinese) |
| ROI z Z < 96 | 15 (dopełniane do 96 w modelu 3D, jak w chinese) |
| ROI ucięte granicą wolumenu (margines < 2 cm) | 31 P (Z), 91 P (X), 92 P (Z) – nerka mieści się w całości |
| ROI z wartościami spoza pola skanu (−3024 HU) | 91 L (1,7% wokseli), 91 P (6%), 207 L (0,5%) – okno HU [−200, 1000] i tak je obcina |

- Przegląd wizualny: pacjenci szczególni (11, 31, 49, 109, 152, 180) i ROI
  ucięte (31, 91, 92) – nerka w środku ramki, kamienie widoczne jako jasne
  ogniska (np. 49 L, 11 P).
- Złogi poza nerkami – w manifeście jako `stones_outside_kidney_rois`
  (decyzja: pacjent zostaje, tylko ROI nerek): **51** (moczowód P),
  **119** (pęcherz).

### Przegląd ROI i kandydaci na złogi (2026-12-11)

```powershell
python tools\barlicki_roi_review.py           # -> 04_wycinanie_roi_nerek/review_candidates.csv, review_summary.md, roi_notes.json (~45 s)
python tools\view_roi_barlicki.py --review     # tylko ROI do przejrzenia, wg priorytetu
python tools\view_roi_barlicki.py 79L          # konkretne ROI
```

- **Kandydat na złóg** (podgląd kroku 5, nie maska): woksele ≥ 150 HU w
  otoczce wypukłej nerki (na każdym przekroju) + 5 mm, ognisko z maksimum
  ≥ 200 HU. Otoczka obejmuje zatokę/miedniczkę (TotalSegmentator ich nie
  bierze), a nie sięga kręgosłupa. Ogniska poza samą otoczką o długości
  ≥ 15 mm są odrzucane – to żebra przylegające do nerki (sprawdzone
  wizualnie; wcześniej margines 10–20 mm dawał głównie kości).
- Wynik: kandydat w **261 / 397 ROI**, u **184 / 200 pacjentów**.
- **Kontrola stron**: 137 pacjentów z kamicą jednostronną wg opisu – najjaśniejsze
  ognisko po stronie z opisu u 122. Anatomicznie: wątroba po prawej u 200/200,
  nerka „prawa” TotalSegmentatora zawsze po stronie wątroby (FFS i HFS) –
  **brak zamiany stron w danych**; rozbieżności to pojedyncze przypadki.
- Ograniczenie: złogi ≤ 3–4 mm w warstwach 2,5 mm po interpolacji mają często
  < 150 HU – próg półautomatyczny trzeba będzie obniżyć albo dorysować ręcznie.

**ROI do przejrzenia: 84 (56 pacjentów)** – P1: 25, P2: 11, P3: 20, P4–5: 28.
Pełna lista wg pacjenta, z fragmentem opisu i czynnością do wykonania:
**`PROBLEMY_PRZED_MASKAMI.md`** (tabela: `04_wycinanie_roi_nerek/review_summary.md`).

Poprawka 2026-12-11: strona złogu w opisie – fragment zdania bez strony
dziedziczy stronę całego zdania (`patient_report_sides`). Dotyczy 24 pacjentów,
np. 206 („…nerki lewej złóg 11 mm // …nerki prawej dwa złogi 1 mm” – obustronna,
zniknął fałszywy alarm „pomyłka strony” dla 206 L), 13 (złóg 5 mm w nerce prawej z
cewnikiem – 13 R już nie P1), 11 L i 102 R (strona „bez kamicy” z ogniskiem →
P3/P1), 135 (złóg 2 mm bez strony – do sprawdzenia obie nerki).

## Krok 5. Maski kamieni (półautomatycznie) – `[~]` PLAN

### Cel – jak ma wyglądać gotowy zbiór (jak `chinese/preprocessed_roi_sdt`)

```
datasets/barlicki/06_zbior_koncowy/
├── main/                                     ← schemat (a) 70/15/15
│   ├── train/ val/ test/                         ← Kamica_nerkowa_N_{L,R}_img.npy  (int16, HU, osie X,Y,Z)
│   │                                            Kamica_nerkowa_N_{L,R}_mask.npy (uint8: 0 tło, 1 kamień, 2 nerka)
│   ├── manifest.json                         ← target_spacing_mm (0.75, 0.75, 1.25), margin_voxels, …,
│   │                                            rois: split, patient_id, side, image_npy, mask_npy, roi_shape,
│   │                                            has_stone, stone_voxels_in_roi (+ scanner, rozmiar z maski)
│   ├── manifest_test_extra.json              ← 6 pacjentów z serią 5 mm (split "test", osobna ocena)
│   └── preprocessing_report.csv
├── scanner_lightspeed/                       ← schemat (b), ten sam układ
├── patient_splits.json                       ← ostateczny podział (krok 6)
└── README.md
```

- Pliki `.npy` – **kopie** z `05_maski_kamieni/unassigned` (nie twarde dowiązania:
  edytor zapisuje maski atomowo, więc dowiązanie by się rozłączyło).
- Manifest musi przejść `src.data.preprocessing.load_manifest` (spacing, splity
  tylko train/val/test, brak przecieku pacjentów) i dać się wczytać datasetom
  3D i 2.5D. Statystyki normalizacji (`norm_stats_zscore_global_train.json`)
  liczy kod treningowy z `train` – nie tworzymy ich ręcznie.

### 5.1 Przygotowanie do rysowania – `[x]` (2026-12-11)

- ROI w `04_wycinanie_roi_nerek/unassigned` (krok 4); maski mają na razie tylko nerkę (2) –
  sprawdzone: etykiety we wszystkich maskach = {0, 2}.
- `tools/barlicki_roi_review.py` → `review_summary.md` (84 ROI do przejrzenia)
  i **`roi_notes.json`** – dla każdego ROI pełny opis, co opis mówi o tej stronie
  (lokalizacja → zakres Z: kielich górny/środkowy/dolny = górna/środkowa/dolna
  1/3 nerki, miedniczka = środek), kandydaci w obrazie z położeniem Z, Y, X
  i zgodnością z opisem, uwagi z przeglądu.
- **`scripts/mask_editor.py` pokazuje te notatki** (sekcja „Opis i podpowiedzi”,
  warstwa „Podpowiedzi” z numerami na obrazie, **G** = skok do następnej
  podpowiedzi). Bez `roi_notes.json` edytor działa jak dotąd (chinese, ICZMP).
- Korekta opisu: **79 – opis stosujemy do nerki lewej** (`REPORT_SIDE_SWAPPED`).

### 5.2 Propozycje masek – `[ ]` (do decyzji)

Skrypt `preprocessing/propose_barlicki_stone_masks.py`:

- **kopiuje** `04_wycinanie_roi_nerek/` (bez `debug_nifti/`) do nowego folderu
  `05_maski_kamieni/` (+ `README.md`) i tylko tam zapisuje maski – etap 04 zostaje
  nietknięty (ROI z samą nerką);
- przed zmianą kopia maski z samą nerką do
  `05_maski_kamieni/masks_backup_sdt/unassigned/` – ten sam mechanizm co edytor,
  więc „Revert” w edytorze wraca do maski bez kamieni;
- etykieta 1 = woksele **≥ 130 HU** (próg z chinese: 91% wokseli kamieni > 130 HU,
  domyślny próg edytora) w ogniskach ze szczytem ≥ 200 HU, w otoczce nerki + 5 mm,
  bez żeber (jak kandydaci z 5.1);
- propozycja tylko tam, gdzie opis mówi o złogu po tej stronie albo nie mówi nic;
  po stronie „bez kamicy” – tylko podpowiedź, maska pusta; znane nie-kamienie
  pomijane (13 P – cewnik);
- `manifest.json` (`has_stone`, `stone_voxels_in_roi`) aktualizowany; status
  przeglądu zostaje `pending` – propozycja **nie jest** zatwierdzeniem.

### 5.3 Ręczny przegląd w edytorze – `[x]` (2026-12-13; walidacja 36 wątpliwych ROI zamknięta 2026-12-14)

**Wynik:** 397/397 ROI przejrzane (234 edited, 142 approved, 21 flagged), 456 kamieni w 234 nerkach, 191/200 pacjentów z kamieniem; kontrola techniczna bez błędów. Szczegóły i lista do walidacji: `05_maski_kamieni/PODSUMOWANIE_PRZEGLADU.md`.

```powershell
.venv\Scripts\python scripts\mask_editor.py --root datasets\barlicki\05_maski_kamieni --split all --sort problems
```

- Kolejność: najpierw 84 ROI z `PROBLEMY_PRZED_MASKAMI.md` (priorytet 1 → 5), potem reszta.
- Postęp widać w `PACJENCI_PODSUMOWANIE.md` (kolumna „maska kamieni”) po
  `python tools\barlicki_patient_summary.py`.
- Każde ROI kończy się statusem: **Shift+A** `approved` (propozycja dobra / pusta
  nerka), **Ctrl+S** `edited` (poprawione), **Shift+F** `flagged` + notatka (wątpliwe).
- Zasady (jak w ICZMP, `iczmp/MASKI_INSTRUKCJA.md`):
  1. zaznaczać **każdy kamień widoczny w ROI**, także w UPJ / moczowodzie, jeśli
     mieści się w ramce – niezaznaczony kamień liczyłby się jako fałszywy alarm;
  2. kamieni poza ROI (51, 78, 81, 119, 128) nie da się zaznaczyć – zostają w manifeście;
  3. nie zaznaczać: zwapnień naczyń, flebolitów, zwapnień w torbielach, kości,
     cewników (13 P);
  4. małe złogi (≤ 3 mm, po interpolacji 120–250 HU): okno „Kamienie”, Smart Seed
     z progiem ~120–150 HU; pędzel, gdy seed łapie za dużo;
  5. niepewne (11 pacjentów z niepewnym opisem i inne) – zaznaczyć wg najlepszej
     oceny + Shift+F z notatką „kamień?” / „zwapnienie – hard negative”.
- Szacunek: ~400 ROI × 1–2 min ≈ 7–12 h pracy; postęp: `mask_editor.py --summary`.

### 5.4 Kontrola jakości masek – `[x]` (2026-12-14)

Kontrola techniczna wszystkich 397 masek bez błędów; walidacja 36 ROI z flagą lub notatką → `05_maski_kamieni/decyzje_walidacji.json` (14 TRENING, 6 TRENING (słaby), 5 negatyw, 11 WYKLUCZ); szczegóły: `05_maski_kamieni/PODSUMOWANIE_PRZEGLADU.md`. Poniżej pierwotny plan kontroli.

Skrypt kontrolny (do napisania) po przeglądzie:

- brak ROI `pending`; lista `flagged` z notatkami do decyzji;
- etykiety tylko {0, 1, 2}; nerka (2) niezmieniona względem kopii w `masks_backup_sdt`;
- statystyki HU kamieni (średnia, % > 130 HU) obok chinese – wyłapanie
  zaznaczeń tkanki miękkiej;
- zgodność z opisem: strona kamienia i największy wymiar z maski vs opis / Excel –
  rozbieżności do drugiego spojrzenia;
- `has_stone` / `stone_voxels_in_roi` w manifeście zgodne z maskami.

## Krok 6. Ostateczny podział pacjentów – `[x]` (2026-12-14)

**Wykonano** skryptem `preprocessing/export_barlicki_final.py` (razem z krokiem 7) → `06_zbior_koncowy/patient_splits.json`. Stratyfikacja: klasa wielkości największego kamienia z masek (none / ≤ 28 / ≤ 315 / > 315 mm³) × tomograf (bez strony – za małe warstwy). Niepewni pacjenci wrócili do zwykłej stratyfikacji (wątpliwe nerki rozstrzygnięte albo wykluczone). main: train 136 / val 29 / test 29 pacjentów (+ test_extra 6); scanner_lightspeed: 121 / 21 / test 52. Poniżej pierwotny plan.

- Nadal **według pacjenta** – obie nerki pacjenta zawsze w tym samym splicie.
- Stratyfikacja z masek: kamica jednostronna / obustronna × wielkość
  największego kamienia (`none` / `small` / `medium` / `large`, progi jak chinese:
  28 i 315 mm³; `none` = brak kamienia w ROI, np. tylko w moczowodzie) × tomograf.
- Bez zmian: wykluczony 134, `test_extra` (5 mm), oba schematy (`main` 70/15/15
  i `scanner_lightspeed`). Niepewni: decyzja po maskach – pewne kamienie wracają
  do zwykłej stratyfikacji, wątpliwe zostają w `test` jako osobna grupa w raporcie.
- `tools/split_barlicki.py` rozbudować o odczyt masek z `05_maski_kamieni/`;
  wynik: `06_zbior_koncowy/patient_splits.json` (`podzial_wstepny/` zostaje jako
  historia); tabela ROI z kamieniem / bez w każdym splicie (jak „Dane” w
  `docs/nauka_modeli.md`).

## Krok 7. Eksport zbioru końcowego – `[x]` (2026-12-14)

**Wykonano:** `06_zbior_koncowy/{main, scanner_lightspeed, test_extra}/manifest.json` + `.npy` (kopia 05; scanner_lightspeed = twarde dowiązania do main). Wykluczone 14 nerek (11 z walidacji, 3 automatycznie: 22 L, 77 L, 135 L – jedyne zaznaczenie ≤ 3 woksele); drobiny ≤ 3 wokseli obok większych złogów usunięte. Weryfikacja: `load_manifest`, pliki, dtype, zgodność wokseli z manifestem, próbki `KidneyStone3DEvalDataset` i `KidneyStone25DEvalDataset`. Opis: `06_zbior_koncowy/README.md`. Poniżej pierwotny plan.

Skrypt `preprocessing/export_barlicki_final.py`:

- dla każdego schematu (`06_zbior_koncowy/main/`, `06_zbior_koncowy/scanner_lightspeed/`):
  kopie `.npy` z `05_maski_kamieni/unassigned/` do `train/ val/ test/`, `manifest.json`
  w formacie chinese, `manifest_test_extra.json`, `preprocessing_report.csv`;
- weryfikacja: `load_manifest` (spacing, splity, przeciek), utworzenie
  datasetów 3D i 2.5D i pobranie próbek, porównanie dtype / osi / etykiet
  z chinese, testy repozytorium;
- opis zbioru (tabela splitów, aparaty, wielkości kamieni) do pracy –
  `06_zbior_koncowy/README.md`.
