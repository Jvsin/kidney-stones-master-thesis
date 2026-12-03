# Podsumowanie preprocessingu zbioru Chinese

## Wynik końcowy

Finalny zbiór do eksperymentów znajduje się w:

```text
datasets/chinese/preprocessed_roi_sdt/
  train/
  val/
  test/
  debug_nifti/
  manifest.json
  preprocessing_report.csv
```

Zawiera:

| Zbiór | Pacjenci przetworzeni | ROI |
| --- | ---: | ---: |
| Train | 180 | 346 |
| Validation | 38 | 74 |
| Test | 39 | 75 |
| **Razem** | **257** | **495** |

Każdy ROI składa się z nieskompresowanego:

- obrazu CT: `*_img.npy`, typ `int16`, wartości HU,
- maski: `*_mask.npy`, typ `uint8`, etykiety `0/1/2`.

Finalny tryb resamplingu maski to **Shape-Based Interpolation (SDT) w
przestrzeni indeksowej wokseli**.

## 1. Dane wejściowe i kontrola jakości

Z oryginalnego zbioru odczytano 260 par NIfTI:

- `*_image.nii.gz`,
- `*_mask.nii.gz`.

Zweryfikowano kształty, affine, spacing, jednostki, kompletność par i etykiety.
Potwierdzono znaczenie masek:

| Etykieta | Znaczenie |
| ---: | --- |
| 0 | tło |
| 1 | kamień |
| 2 | nerki |

Pacjenta `wd0218_ps` usunięto z podziału, ponieważ etykieta 1 zaznaczała całą
nerkę zamiast kamienia. Oryginalne pliki pozostały na dysku.

## 2. Podział pacjentów

Pozostałych 259 pacjentów podzielono na poziomie `patient_id`, nigdy na poziomie
przekrojów ani patchy:

- Train: 181 pacjentów,
- Validation: 39,
- Test: 39,
- proporcje około 70% / 15% / 15%,
- seed: `42`.

Podział był stratyfikowany według:

1. obecności kamienia,
2. objętości największego pojedynczego kamienia.

| Klasa | Definicja |
| --- | --- |
| Brak kamienia | `V = 0 mm³` |
| Mały | `0 < V ≤ 28 mm³` |
| Średni | `28 < V ≤ 315 mm³` |
| Duży | `V > 315 mm³` |

Objętość policzono jako liczbę wokseli największej 6-spójnej składowej etykiety
1 pomnożoną przez objętość woksela. Nie sumowano objętości wielu kamieni u
jednego pacjenta.

## 3. Ujednolicenie orientacji

Każdy obraz i odpowiadającą mu maskę przekształcono do orientacji `RAS` bez
interpolacji i bez resamplingu:

- X rośnie od lewej do prawej,
- Y rośnie do tyłu/do przodu zgodnie z orientacją RAS,
- Z rośnie od stóp do głowy.

Zachowano oryginalne intensywności, spacing, kształty i etykiety. Obraz oraz
maska otrzymały tę samą transformację i affine.

Wynik po tym etapie:

```text
datasets/chinese/preprocessed_ras/
```

Dodatkowo wykluczono:

| Pacjent | Powód |
| --- | --- |
| `wd0097_ps` | geometria obrazu i maski jest różna |
| `wd0232_ps` | geometria obrazu i maski jest różna |

Po wszystkich wykluczeniach pozostaje **257 pacjentów**.

## 4. Resampling CT i maski

Dla każdego z 257 pacjentów wykonano resampling do spacingu:

```text
X = 0.75 mm
Y = 0.75 mm
Z = 1.25 mm
```

### Obraz CT

CT resamplowano przez `nibabel.processing.resample_to_output`:

- interpolacja trójliniowa `order=1`,
- wypełnienie poza obrazem `cval=-1024`,
- wynik zaokrąglono i zapisano jako `int16`,
- bez clippowania i normalizacji,
- surowe wartości HU zostały zachowane.

### Maska

Finalny wariant używa `sdt`:

1. Dla każdej klasy osobno — najpierw `2`, następnie `1` — utworzono binarną
   maskę klasy.
2. Wyznaczono bounding box klasy z zapasem 10 wokseli.
3. Tylko wewnątrz tego podwolumenu obliczono dwa pola EDT i ich różnicę:

   ```text
   SDT = distance_inside - distance_outside
   ```

4. SDT wklejono do pełnego wolumenu `float32` wypełnionego wartością `-100`.
5. Pole SDT resamplowano liniowo dokładnie na siatkę `img_res`.
6. Binarną maskę odzyskano warunkiem `sdt_res > 0`.
7. Nerki (`2`) nanoszono jako pierwsze, a kamień (`1`) jako ostatni, aby
   zachować priorytet kamienia.

Przed pełnym uruchomieniem porównano SDT z fizycznym `sampling=orig_spacing` i
wersję indeksową na pięciu najmniejszych przypadkach:

- średni stosunek objętości z próbkowaniem fizycznym: `0,354`,
- średni stosunek w przestrzeni indeksowej: `0,524`.

Wybrano SDT w przestrzeni indeksowej, ponieważ w porównywalnym stopniu mniej
kurczył bardzo małe kamienie. Dla każdej składowej kamienia, która zniknęła po
SDT, zachowano fallback nearest-neighbor `order=0`.

## 5. Wyodrębnienie nerek

Po resamplingu utworzono `roi_union = mask > 0`, łącząc kamień i nerki.
Następnie:

1. znaleziono 3D składowe 6-spójne,
2. odfiltrowano składowe o objętości nie większej niż 15 000 mm³,
3. zachowano maksymalnie dwie największe składowe,
4. uporządkowano je według średniej współrzędnej X:
   - mniejsze X: `L`,
   - większe X: `R`,
   - jeden komponent: `single`,
5. do bounding box dodano margines:
   - 27 wokseli w X,
   - 27 wokseli w Y,
   - 16 wokseli w Z,
   - odpowiadające około 20 mm w każdej osi.

Obraz i maska były wycinane tym samym bounding boxem. Dla debug NIfTI affine
ROI zostało przesunięte o dokładny indeks początku wycinka, dzięki czemu obraz
i maska mają identyczną macierz affine.

## 6. Kontrola kamieni podczas przetwarzania

Dla każdego pacjenta zapisano:

- liczbę wokseli kamienia przed resamplingiem,
- liczbę wokseli kamienia po resamplingu,
- liczbę wokseli kamienia pozostającą w ROI,
- objętości i ich stosunek,
- średnie i maksymalne HU w masce kamienia,
- procent wokseli kamienia z `HU > 130`,
- liczbę identycznych sąsiednich warstw Z,
- liczbę zastosowań fallbacku,
- liczbę wokseli nerki,
- czas przetwarzania.

Podsumowanie pełnego SDT:

- średni stosunek objętości małych kamieni: `0,6098`,
- minimalny stosunek małych kamieni: `0,4132`,
- średni stosunek pozostałych kamieni: `0,9477`,
- średnie HU: `547,71` przed i `544,91` po,
- HU > 130: `91,43%` przed i `90,85%` po,
- 41 identycznych sąsiednich par warstw Z,
- 5 składowych wymagało fallbacku.

## 7. Jawne ostrzeżenia

Pełny przebieg nie ukrył przypadków problematycznych:

| Pacjent | Objaw |
| --- | --- |
| `wd0144_ps` | kamień poza wykrytą nerką; `roi_count=1`, kamień nie trafił do ROI |
| `wd0182_ps` | brak maski nerki, kamień nie trafił do ROI |
| `wd0188_ps` | brak maski nerki, kamień nie trafił do ROI |

Flaga `--exclude-cropped-stone-patients` pozostawała wyłączona, więc przypadki
pozostają w `preprocessing_report.csv`. Generator umożliwia jawne usunięcie ich
ROI w osobnym, filtrowanym zbiorze.

## 8. Dane debugowe

Automatyczne pliki NIfTI zapisano dla:

- `wd0000_ps`,
- `wd0002_ps`,
- `wd0005_ps`,
- `wd0023_ps`,
- `wd0249_ps`.

Następnie dodano losową kontrolę 30 pacjentów z kamieniem:

- 10 train,
- 10 validation,
- 10 test,
- seed `42`.

Lista znajduje się w:

```text
datasets/chinese/preprocessed_roi_sdt/debug_nifti/selection_seed_42.csv
```

## 9. Odtwarzalność

Najważniejsze polecenia:

```powershell
python tools\split_chinese.py
python preprocessing\preprocess_chinese_orientation.py
python preprocessing\preprocess_chinese_roi.py --output datasets\chinese\preprocessed_roi_sdt --mask-mode sdt --workers 4
python preprocessing\export_roi_debug_nifti.py --count-per-split 10 --seed 42 --workers 4
```

Finalny manifest i raport:

- `datasets/chinese/preprocessed_roi_sdt/manifest.json`,
- `datasets/chinese/preprocessed_roi_sdt/preprocessing_report.csv`.

Pliki `.npy` są ignorowane przez Git; w repozytorium pozostają kod, testy,
manifesty, raporty i lista przypadków kontrolnych.
