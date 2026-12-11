# Właściwe skany – zbiór Barlicki

Jedna natywna (bez kontrastu) seria TK na pacjenta, gotowa do tworzenia masek kamieni.
Wygenerowano skryptem `preprocessing/build_barlicki_selection.py` – uruchom go ponownie po dograniu danych.

> Zawiera opisy badań z pliku „tylko do użytku wewnętrznego”. Folder jest w `.gitignore`.

## Zawartość

- `original/` – surowe foldery pobrane z PACS (wszystkie serie).
- `wlasciwe_skany/Kamica_nerkowa_N/dicom/` – pliki DICOM wybranej serii (twarde dowiązania do oryginałów: nie zajmują dodatkowego miejsca, usunięcie tutaj nie usuwa oryginału).
- `wlasciwe_skany/Kamica_nerkowa_N/opis.txt` – parametry skanu, dane o złogach, zdania o złogach i pełny opis.
- `pacjenci.xlsx` – arkusze `Pacjenci` (wszystko w jednej tabeli), `Serie_kandydaci` (wszystkie rozważane serie, wybrana na zielono), `Pominieci`.
- `pacjenci.csv` – to samo co arkusz `Pacjenci`, bez pełnego opisu (separator `;`).

## Podsumowanie

- Pacjentów z wybraną serią: **201** (wybrane: 191, rezerwa: 10)
- Pominiętych: 9 – Kamica_nerkowa_28 (brak obrazów CT (folder pusty lub tylko plik SR)), Kamica_nerkowa_30 (brak obrazów CT (folder pusty lub tylko plik SR)), Kamica_nerkowa_40 (brak obrazów CT (folder pusty lub tylko plik SR)), Kamica_nerkowa_140 (brak obrazów CT (folder pusty lub tylko plik SR)), Kamica_nerkowa_143 (brak obrazów CT (folder pusty lub tylko plik SR)), Kamica_nerkowa_146 (brak obrazów CT (folder pusty lub tylko plik SR)), Kamica_nerkowa_167 (brak obrazów CT (folder pusty lub tylko plik SR)), Kamica_nerkowa_183 (brak obrazów CT (folder pusty lub tylko plik SR)), Kamica_nerkowa_199 (brak obrazów CT (folder pusty lub tylko plik SR))
- Do ręcznej weryfikacji: 1 – Kamica_nerkowa_134
- Grubość warstwy: 0.625 mm: 6, 1.25 mm: 14, 2.5 mm: 175, 5 mm: 6
- Kernel: STANDARD: 199, SOFT: 1, LUNG: 1
- Aparaty: GE Revolution CT: 87, GE LightSpeed VCT: 59, GE Optima CT540: 55

## Jak wybrano serię

1. Tylko serie CT z `ImageType` = ORIGINAL/PRIMARY/AXIAL i ≥ 30 obrazami (odpada scout, raport dawki, zrzuty, rekonstrukcje syngo.via, SR).
2. Tylko faza natywna: pusty znacznik `ContrastBolusAgent` i brak nazwy fazy kontrastowej w opisie serii.
3. Najpierw miękki filtr (`STANDARD`), potem najcieńsze warstwy, potem najwięcej obrazów.

## Kolumny tabeli `Pacjenci`

| Kolumna | Znaczenie |
|---|---|
| Pacjent, Lp. (Excel), Lista | folder, wiersz w oryginalnym Excelu, lista wybrane/rezerwa |
| Do weryfikacji, Uwagi do wyboru serii | czy wybór serii wymaga sprawdzenia i dlaczego |
| StudyInstanceUID (badanie) | identyfikator **całego badania** (wspólny dla wszystkich serii pacjenta) |
| SeriesInstanceUID (seria), Nr serii, Opis serii | identyfikator i numer **wybranej serii** |
| Grubość warstwy mm, Odstęp między warstwami mm | grubość przekroju i odległość między środkami przekrojów (do resamplingu używaj odstępu) |
| Liczba warstw, Zakres osi z mm, Warstwy równomierne | geometria wolumenu; NIE = przerwy/duplikaty warstw |
| PixelSpacing mm, Rozmiar obrazu | rozmiar piksela w płaszczyźnie (x, y) i liczba pikseli |
| Kernel | filtr rekonstrukcji (STANDARD = tkanki miękkie) |
| Producent, Model aparatu, Stacja, kVp, mA | tomograf i parametry lampy |
| RescaleSlope, RescaleIntercept | przeliczenie wartości pikseli na HU |
| Największy / Najmniejszy złóg mm, Przedział wielkości | z Excela (wyciągnięte z opisu przez szpital) |
| Mnogie, Odlewowa, Lewa, Prawa, Obustronnie, Kielich, Miedniczka, Złóg w moczowodzie, Złóg w pęcherzu, Zastój / wodonercze | flagi 0/1 z Excela – gdzie szukać złogów |
| Zdania o złogach (z opisu) | zdania z opisu dotyczące złogów nerek / dróg moczowych (bez pęcherzyka żółciowego) – **najważniejsze przy rysowaniu masek** |
| Wymiary złogów z opisu (mm), Szacowana liczba złogów | automatycznie wyciągnięte z tych zdań – orientacyjne (heurystyka), zawsze sprawdź zdania |
| Opis | pełny opis radiologa |

Opis nie podaje dokładnej liczby złogów dla każdego pacjenta – często pisze „liczne drobne złogi” albo tylko największy. Ostateczną liczbę ustalisz dopiero przy rysowaniu maski.
