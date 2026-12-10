# Raport zgodności: zbiór Barlicki (DICOM ↔ Excel)

Źródło opisów: `kamica-nerkowa-BLI-2026-12-09-0202.xlsx`, arkusz `Do_pobrania` (240 wierszy). Szczegóły w pliku `raport_zgodnosci_barlicki.xlsx` (arkusze: Podsumowanie, Pacjenci, Excel_bez_danych, Serie).

> Raport zawiera dane z pliku oznaczonego jako „tylko do użytku wewnętrznego”. Leży w `datasets/barlicki/`, który jest w `.gitignore`.

## Wnioski

- **Wszystkie 210 folderów ma swój wiersz z opisem w Excelu.** Folder `Kamica_nerkowa_N` = wiersz `Lp. N` w arkuszu `Do_pobrania`; dla wszystkich folderów z danymi StudyInstanceUID z DICOM zgadza się z Excelem, podobnie Accession number. Nie ma folderów spoza Excela ani pomyłek w przypisaniu.
- **Użytecznych badań CT jest 201, nie 210.** 9 folderów z listy 'wybrane' nie ma obrazów: 28, 30, 40, 140, 143, 146, 167, 183, 199 (puste albo tylko 1 plik SR). Trzeba je pobrać ponownie albo zastąpić badaniami z rezerwy (Lp. 211–240, jeszcze niepobrane).
- Foldery 201–210 to badania z listy **rezerwa**, nie 'wybrane'.
- Pozostałe uwagi są drobne: brakuje pojedynczych obrazów w seriach pomocniczych (Results Viewing z syngo.via, Smart Prep), daty różnią się o 1 dzień (2 przypadki), w 2 przypadkach płeć nie jest uzupełniona nigdzie, a w 1 przypadku Excel podaje ujemny wiek (Lp. 75). Wszystkie serie diagnostyczne (natywna, fazy kontrastowe) są kompletne.
- Kolumny `Pobrane na vir-pacs`, `Nazwa na vir-pacs` i `Stan na vir-pacs` w Excelu są nieaktualne (wypełnione tylko dla Lp. 1–4).

## Jak dopasowano foldery do Excela

Kolumna `Nazwa na vir-pacs` w Excelu jest wypełniona tylko dla 4 badań (reszta ma status „w kolejce”, excel został wygenerowany przed końcem pobierania). Dlatego dopasowanie zrobiono po **StudyInstanceUID** odczytanym z nagłówków DICOM. Wynik: folder `Kamica_nerkowa_N` odpowiada wierszowi `Lp. N` we wszystkich folderach, które zawierają dane.

## Podsumowanie

| Pozycja | Wartość |
|---|---|
| Folderów pacjentów w datasets/barlicki | 210 |
|   w tym z obrazami CT (użyteczne) | 201 |
|   w tym puste | 7 |
|   w tym tylko 1 plik SR (bez CT) | 2 |
| Wierszy w arkuszu Do_pobrania | 240 |
|   wybrane / rezerwa | 200 / 40 |
| Folderów z wierszem w Excelu (Kamica_nerkowa_N ↔ Lp. N) | 210 |
| Folderów z StudyInstanceUID zgodnym z Excelem | 203 |
| Folderów z opisem (kolumna Opis) w Excelu | 210 |
| Status OK | 181 |
| Status UWAGA | 20 |
| Status BŁĄD | 9 |
| Pobrane (z CT) z listy 'wybrane' | 191 / 200 |
| Pobrane (z CT) z listy 'rezerwa' | 10 / 40 |
| Łączna liczba plików DICOM | 134031 |

## Typy problemów (BŁĄD)

| Problem | Folderów |
|---|---|
| folder pusty (brak DICOM) | 7 |
| brak serii CT (tylko plik SR) – pobranie nieudane | 2 |

## Typy uwag (UWAGA)

| Uwaga | Folderów |
|---|---|
| brakuje części serii pomocniczych (Results Viewing / Smart Prep) – nieistotne | 15 |
| brak manifest.json | 3 |
| data badania różni się o 1 dzień | 2 |
| płeć nieuzupełniona w DICOM i w Excelu | 2 |
| niezgodny wiek (błąd w Excelu) | 1 |

## Foldery ze statusem innym niż OK

| Folder | Status | Lista (Excel) | Problemy | Uwagi |
|---|---|---|---|---|
| Kamica_nerkowa_21 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 4/5 |
| Kamica_nerkowa_28 | BŁĄD | wybrane | brak serii CT (tylko plik SR) – pobranie nieudane | brak manifest.json |
| Kamica_nerkowa_30 | BŁĄD | wybrane | folder pusty (brak DICOM) |  |
| Kamica_nerkowa_35 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 6/7 |
| Kamica_nerkowa_40 | BŁĄD | wybrane | folder pusty (brak DICOM) |  |
| Kamica_nerkowa_60 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS MM ONCOLOGY READING 4/5 |
| Kamica_nerkowa_69 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 3/4 |
| Kamica_nerkowa_74 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 21/22; RESULTS VIEWING 1/2 |
| Kamica_nerkowa_75 | UWAGA | wybrane |  | wiek DICOM 036Y ≠ Excel -63 – ujemny wiek w Excelu, błąd w Excelu |
| Kamica_nerkowa_78 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 5/6 |
| Kamica_nerkowa_81 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 3/4 |
| Kamica_nerkowa_87 | UWAGA | wybrane |  | brak manifest.json; brak części serii pomocniczych (bez znaczenia dla segmentacji): SMART PREP SERIES 0/6 |
| Kamica_nerkowa_112 | UWAGA | wybrane |  | data DICOM 20240427 vs Excel 2024-04-26 (różnica 1 dnia, np. badanie około północy) |
| Kamica_nerkowa_118 | UWAGA | wybrane |  | płeć nieuzupełniona ani w DICOM, ani w Excelu |
| Kamica_nerkowa_125 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 2/3 |
| Kamica_nerkowa_132 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 6/7 |
| Kamica_nerkowa_140 | BŁĄD | wybrane | folder pusty (brak DICOM) |  |
| Kamica_nerkowa_143 | BŁĄD | wybrane | folder pusty (brak DICOM) |  |
| Kamica_nerkowa_145 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 0/1 |
| Kamica_nerkowa_146 | BŁĄD | wybrane | folder pusty (brak DICOM) |  |
| Kamica_nerkowa_152 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 0/1 |
| Kamica_nerkowa_167 | BŁĄD | wybrane | brak serii CT (tylko plik SR) – pobranie nieudane | brak manifest.json |
| Kamica_nerkowa_175 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 4/5 |
| Kamica_nerkowa_183 | BŁĄD | wybrane | folder pusty (brak DICOM) |  |
| Kamica_nerkowa_190 | UWAGA | wybrane |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 3/4 |
| Kamica_nerkowa_199 | BŁĄD | wybrane | folder pusty (brak DICOM) |  |
| Kamica_nerkowa_203 | UWAGA | rezerwa |  | brak części serii pomocniczych (bez znaczenia dla segmentacji): RESULTS VIEWING 1/2 |
| Kamica_nerkowa_204 | UWAGA | rezerwa |  | płeć nieuzupełniona ani w DICOM, ani w Excelu |
| Kamica_nerkowa_208 | UWAGA | rezerwa |  | data DICOM 20101210 vs Excel 2010-12-09 (różnica 1 dnia, np. badanie około północy) |

## Wiersze Excela bez danych DICOM

| Powód | Lp. | Lista | Data badania | Przedział wielkości | Kontrast wg nazwy procedury RIS |
|---|---|---|---|---|---|
| tylko 1 plik SR, brak CT | 28 | wybrane | 2013-02-18 | <5 mm | bez kontrastu |
| folder pusty | 30 | wybrane | 2016-04-20 | 5–9 mm | bez kontrastu |
| folder pusty | 40 | wybrane | 2010-04-01 | ≥20 mm lub odlewowa | bez kontrastu |
| folder pusty | 140 | wybrane | 2014-12-01 | ≥20 mm lub odlewowa | z kontrastem |
| folder pusty | 143 | wybrane | 2015-01-15 | 10–19 mm | z kontrastem |
| folder pusty | 146 | wybrane | 2014-09-29 | 10–19 mm | z kontrastem |
| tylko 1 plik SR, brak CT | 167 | wybrane | 2013-12-05 | 5–9 mm | z kontrastem |
| folder pusty | 183 | wybrane | 2014-02-01 | 10–19 mm | z kontrastem |
| folder pusty | 199 | wybrane | 2010-06-19 | 10–19 mm | z kontrastem |
| brak folderu (nie pobrano) | 211 | rezerwa | 2013-05-18 | 10–19 mm | z kontrastem |
| brak folderu (nie pobrano) | 212 | rezerwa | 2025-09-19 | <5 mm | z kontrastem |
| brak folderu (nie pobrano) | 213 | rezerwa | 2013-11-29 | 5–9 mm | z kontrastem |
| brak folderu (nie pobrano) | 214 | rezerwa | 2012-05-05 | 10–19 mm | z kontrastem |
| brak folderu (nie pobrano) | 215 | rezerwa | 2024-12-18 | <5 mm | z kontrastem |
| brak folderu (nie pobrano) | 216 | rezerwa | 2012-08-21 | 5–9 mm | z kontrastem |
| brak folderu (nie pobrano) | 217 | rezerwa | 2023-12-07 | <5 mm | z kontrastem |
| brak folderu (nie pobrano) | 218 | rezerwa | 2011-11-10 | 5–9 mm | z kontrastem |
| brak folderu (nie pobrano) | 219 | rezerwa | 2011-06-10 | 10–19 mm | z kontrastem |
| brak folderu (nie pobrano) | 220 | rezerwa | 2023-01-03 | ≥20 mm lub odlewowa | z kontrastem |
| brak folderu (nie pobrano) | 221 | rezerwa | 2010-08-16 | 5–9 mm | z kontrastem |
| brak folderu (nie pobrano) | 222 | rezerwa | 2022-12-29 | <5 mm | z kontrastem |
| brak folderu (nie pobrano) | 223 | rezerwa | 2010-05-20 | 10–19 mm | z kontrastem |
| brak folderu (nie pobrano) | 224 | rezerwa | 2025-07-29 | 5–9 mm | z kontrastem |
| brak folderu (nie pobrano) | 225 | rezerwa | 2021-11-10 | <5 mm | z kontrastem |
| brak folderu (nie pobrano) | 226 | rezerwa | 2024-04-10 | 10–19 mm | z kontrastem |
| brak folderu (nie pobrano) | 227 | rezerwa | 2024-09-17 | 5–9 mm | z kontrastem |
| brak folderu (nie pobrano) | 228 | rezerwa | 2020-10-02 | <5 mm | z kontrastem |
| brak folderu (nie pobrano) | 229 | rezerwa | 2022-01-12 | ≥20 mm lub odlewowa | z kontrastem |
| brak folderu (nie pobrano) | 230 | rezerwa | 2023-08-30 | 5–9 mm | z kontrastem |
| brak folderu (nie pobrano) | 231 | rezerwa | 2023-02-07 | 10–19 mm | z kontrastem |
| brak folderu (nie pobrano) | 232 | rezerwa | 2019-12-05 | <5 mm | z kontrastem |
| brak folderu (nie pobrano) | 233 | rezerwa | 2022-04-13 | 5–9 mm | z kontrastem |
| brak folderu (nie pobrano) | 234 | rezerwa | 2013-02-21 | 10–19 mm | z kontrastem |
| brak folderu (nie pobrano) | 235 | rezerwa | 2018-10-31 | <5 mm | z kontrastem |
| brak folderu (nie pobrano) | 236 | rezerwa | 2021-12-23 | 5–9 mm | z kontrastem |
| brak folderu (nie pobrano) | 237 | rezerwa | 2017-12-04 | <5 mm | z kontrastem |
| brak folderu (nie pobrano) | 238 | rezerwa | 2020-08-27 | 5–9 mm | z kontrastem |
| brak folderu (nie pobrano) | 239 | rezerwa | 2012-04-05 | 10–19 mm | z kontrastem |
| brak folderu (nie pobrano) | 240 | rezerwa | 2022-01-10 | ≥20 mm lub odlewowa | z kontrastem |

## Rozkład wielkości złogów: plan vs. pobrane

| Przedział | plan (wybrane) | pobrane (wybrane) | pobrane (rezerwa) | pobrane razem |
|---|---|---|---|---|
| <5 mm | 60 | 59 | 3 | 62 |
| 5–9 mm | 70 | 68 | 4 | 72 |
| 10–19 mm | 50 | 46 | 2 | 48 |
| ≥20 mm lub odlewowa | 20 | 18 | 1 | 19 |

## Co sprawdzono dla każdego folderu

- czy istnieje wiersz `Lp. N` w arkuszu `Do_pobrania` i czy ma niepusty `Opis`,
- czy folder zawiera pliki DICOM i czy wszystkie należą do jednego badania (StudyInstanceUID),
- zgodność StudyInstanceUID, Accession number, daty badania, płci i wieku (±1 rok) z Excelem,
- kompletność względem `manifest.json` (liczba plików ogółem i w każdej serii, status zapisu),
- obecność serii CT i liczba obrazów CT względem kolumn `Obrazy TK` i `Największa seria TK`.
