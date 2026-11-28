# Podsumowanie przygotowania zbioru Chinese

## Finalny zbiór

| Zbiór | Pacjenci | Bez kamienia | Małe | Średnie | Duże |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 180 | 35 | 10 | 27 | 108 |
| Validation | 38 | 8 | 2 | 6 | 22 |
| Test | 39 | 8 | 2 | 6 | 23 |
| **Razem** | **257** | **51** | **14** | **39** | **153** |

Finalny zbiór zawiera **206 pacjentów z kamieniem** i **51 bez kamienia**.
Podział jest rozłączny na poziomie identyfikatora pacjenta — żaden pacjent nie
występuje jednocześnie w train, validation i test.

Podział bazuje na proporcjach 70% / 15% / 15%, ziarnie losowym `42` i
stratyfikacji według obecności kamienia oraz wielkości największego kamienia.

## Klasy wielkości

Etykieta `1` oznacza kamień, a etykieta `2` oznacza nerki. Dla każdego pacjenta
wyznaczono największą składową 3D etykiety `1` połączoną ścianami, następnie jej
objętość:

\[
V = N_{\text{wokseli}} \times spacing_x \times spacing_y \times spacing_z
\]

| Klasa | Objętość największego kamienia |
| --- | --- |
| Mały | `0 < V ≤ 28 mm³` |
| Średni | `28 < V ≤ 315 mm³` |
| Duży | `V > 315 mm³` |

Nie sumowano objętości wielu kamieni u jednego pacjenta. Klasy są obecne we
wszystkich trzech podzbiorach, ale validation i test zawierają po zaledwie
2 pacjentów z małym kamieniem.

## Wykluczenia

| Pacjent | Powód |
| --- | --- |
| `wd0218_ps` | Etykieta 1 zaznacza całą nerkę zamiast kamienia |
| `wd0097_ps` | Różna geometria obrazu i maski |
| `wd0232_ps` | Różna geometria obrazu i maski |

Pliki źródłowe pozostają nietknięte. Wykluczenia dotyczą manifestu i finalnego
zestawu preprocessed.

## Preprocessing

Finalne dane znajdują się w:

```text
datasets/chinese/preprocessed_ras/
  train/
  val/
  test/
  manifest.json
```

Wszystkie 257 par obraz–maska mają:

- orientację `RAS`,
- osi X/Y/Z w kierunkach prawo/przód/góra,
- rosnące indeksy osi Z od stóp do głowy,
- zgodną geometrię obrazu i maski,
- identyczną transformację obrazu i maski,
- zachowane oryginalne intensywności, spacing i etykiety.

Reorientacja polega na zmianie ułożenia osi bez interpolacji i bez zmiany
wartości wokseli. Nie wykonano resamplingu do wspólnego rozmiaru lub spacingu.

## Główne wnioski

- Podział pacjentów według klas wielkości jest zbilansowany.
- Na poziomie wokseli duże kamienie silnie dominują.
- Małe kamienie stanowią tylko 14 pacjentów, dlatego ich wyniki w validation
  i test należy interpretować ostrożnie.
- Finalny preprocessing jest odtwarzalny przez
  `python preprocessing\preprocess_chinese_orientation.py`.
- Manifesty:
  - podział przed wykluczeniami geometrycznymi: `patient_splits.json`,
  - finalny zestaw RAS: `preprocessed_ras/manifest.json`.
