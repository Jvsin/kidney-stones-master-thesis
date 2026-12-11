# TotalSegmentator – zbiór Barlicki (krok 3)

Stan na 2026-12-11. Plan całego zbioru i decyzje: `../PLAN.md`.

## Po co ten krok

Zbiór Barlicki nie ma masek. Żeby wyciąć ROI nerek (krok 4) i ograniczyć
półautomatyczne szukanie kamieni do nerek (krok 5), trzeba najpierw wiedzieć,
gdzie są nerki. Robi to TotalSegmentator, tak jak w ICZMP.

## Jak został uruchomiony

| | |
|---|---|
| Narzędzie | TotalSegmentator 2.18.0 (nnU-Net), zadanie `total` – pełny model, nie `--fast` |
| Środowisko | `.venv-totalseg` (Python 3.12, PyTorch z CUDA), GPU RTX 5070 |
| Skrypt | `preprocessing/run_totalseg_barlicki.py` |
| Wejście | `preprocessed_ras/Kamica_nerkowa_N/Kamica_nerkowa_N_image.nii.gz` (HU, RAS, oryginalny spacing) |
| Wagi i pliki tymczasowe | `.cache/totalsegmentator`, `.cache/tmp` (dysk D:) |
| Data | 2026-12-10 (29 pacjentów testowych + pacjent 180) i 2026-12-10/11 (pozostałych 171) |
| Czas | 201 pacjentów, łącznie **4,6 h**; na pacjenta mediana 81 s (56–151 s) |

```powershell
.\.venv-totalseg\Scripts\python preprocessing\run_totalseg_barlicki.py              # wszyscy (gotowi są pomijani)
.\.venv-totalseg\Scripts\python preprocessing\run_totalseg_barlicki.py --patient 31 --overwrite
```

## Co jest w folderze `totalseg/`

```
totalseg/
├── PODSUMOWANIE.md                       ← ten plik
├── summary.json                          ← czasy, objętości, ostrzeżenia dla każdego pacjenta
└── Kamica_nerkowa_N/                     ← 201 folderów (pacjenci z preprocessed_ras)
    └── Kamica_nerkowa_N_totalseg.nii.gz  ← maska wieloetykietowa (ok. 1 MB)
```

Razem ok. 210 MB. Brak plików `*.partial.nii.gz` – każdy przebieg zakończył się
poprawnie.

**Maska `Kamica_nerkowa_N_totalseg.nii.gz`**

- Ta sama siatka co obraz z `preprocessed_ras` (kształt i affine sprawdzone dla
  każdego pacjenta) – woksel maski odpowiada wokselowi obrazu 1:1.
- Wartości to etykiety zadania `total` (ok. 117 struktur: narządy, kości,
  naczynia, mięśnie). Do dalszej pracy potrzebne są tylko:

| Etykieta | Struktura |
|---:|---|
| 2 | nerka prawa |
| 3 | nerka lewa |
| 21 | pęcherz moczowy |

  Pełna lista: `totalsegmentator.map_to_binary.class_map["total"]`.
- Maska nerki obejmuje głównie miąższ; zatoka nerkowa (tłuszcz, miedniczka)
  często zostaje poza maską („dziura” w środku nerki na przekrojach) – kamienie
  w miedniczce i kielichach mogą leżeć poza maską albo na jej brzegu. ROI w kroku 4 ma margines ~2 cm,
  więc to nie przeszkadza; przy półautomatycznym szukaniu kamieni (krok 5)
  maskę nerki trzeba poszerzyć.

**`summary.json`**

```json
{
  "task": "total",
  "patients": {
    "Kamica_nerkowa_1": {
      "seconds": 92.4,
      "mask": "Kamica_nerkowa_1/Kamica_nerkowa_1_totalseg.nii.gz",
      "volumes_ml": {"kidney_right": 122.3, "kidney_left": 145.0, "urinary_bladder": 161.4},
      "warnings": []
    },
    ...
  },
  "labels": {"kidney_right": 2, "kidney_left": 3, "urinary_bladder": 21}
}
```

Ostrzeżenie pojawia się, gdy nerki brak
albo jej objętość jest poza zakresem 20–400 ml.

## Wyniki

| Objętość [ml] | Nerka prawa | Nerka lewa | Pęcherz |
|---|---:|---:|---:|
| mediana | 156 | 152 | 111 |
| 5–95 percentyl | 84–268 | 78–249 | 0–428 |
| min – max | 0 – 394 | 0 – 445 | 0 – 1358 |

- Pęcherz = 0 ml u 46 pacjentów – skan kończy się powyżej miednicy; bez
  znaczenia dla ROI nerek.
- **ROI nerek do wycięcia w kroku 4: 397** (nerki > 15 ml) – 197 pacjentów
  z dwiema nerkami i 3 z jedną (49, 152, 189). Pacjent 134 jest wykluczony.

## Ostrzeżenia i kontrola

Ostrzeżenia: 6 pacjentów. Wszystkie sprawdzone z opisem badania i w obrazie:

| Pacjent | Ostrzeżenie | Wyjaśnienie | Decyzja |
|---|---|---|---|
| 49 | brak nerki P | stan po nefrektomii prawej | jedno ROI (L) |
| 189 | brak nerki P | prawa nerka usunięta | jedno ROI (L) |
| 152 | nerka L 0,4 ml | jedyna nerka prawa; 0,4 ml to fałszywy fragment | jedno ROI (P), fragment odpada przy progu 15 ml |
| 109 | obie ~18 ml | nerki małe, marskie | oba ROI (> 15 ml) |
| 29 | nerka L 445 ml | obie nerki powiększone (NP 145 mm, NL 133 mm), poszerzone miedniczki | oba ROI (duże) |
| 134 | brak obu nerek | wybrana seria to sama klatka piersiowa – nerek nie ma w obrazie | **wykluczony z każdego zbioru** (2026-12-11) |

Dodatkowe sprawdzenia (bez ostrzeżenia):

- Nerki < 40 ml: **11** (P 23 ml – mała, zepchnięta przez dużą strukturę po
  prawej; sprawdzić ROI w kroku 4), **34** (L 22 ml – mała, marska, zgodnie
  z opisem).
- Asymetria: **13** (P 68 ml, L 215 ml – prawa nerka z cewnikiem, skolioza;
  maska poprawna).
- Ucięcie przez granicę skanu: żadna maska nie dotyka pierwszej ani ostatniej
  warstwy. Wyjątek widoczny tylko w obrazie: **31** – skan klatki i górnej
  części brzucha, dolne bieguny obu nerek tuż nad dolną granicą skanu.
- Przegląd wizualny (przekrój czołowy przez nerki) wszystkich 30 pacjentów
  z pierwszego przebiegu: maski leżą na nerkach, nerka prawa po stronie
  wątroby.

Lista wszystkich nietypowych pacjentów: `../PLAN.md`, sekcja „Pacjenci
szczególni”.

## Jak przeglądać

```powershell
python tools\view_totalseg_barlicki.py 31
```

Trzy przekroje z maską nerek (P magenta, L cyjan) i ramkami ROI, które wytnie
krok 4 (największa spójna część nerki + margines ~2 cm, nerki ≤ 15 ml bez
ROI). Pod obrazem dane o złogach z opisu. Jeśli nerka jest źle
posegmentowana, można narysować ręczne ROI – zapis do
`../roi_overrides.json` (na razie pusty / nieistniejący: żadne ręczne ROI nie
było potrzebne).

## Następny krok

Krok 4: resampling do (0,75; 0,75; 1,25) mm i wycięcie ROI nerek w formacie
`chinese/preprocessed_roi_sdt` (wzór: `preprocessing/preprocess_iczmp_roi.py`).
