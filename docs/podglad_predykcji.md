# Podgląd predykcji modelu

Pokazuje, co wyuczony model zaznacza na zbiorach testowych. Dla każdej nerki (ROI) widać, które kamienie z maski wykrył, które pominął i co zaznaczył fałszywie.

## Uruchomienie

W terminalu VS Code (PowerShell), w katalogu repo:

```powershell
.\scripts\podglad.ps1
```

Skrypt liczy podgląd dla trzech zbiorów testowych (Chinese, Barlicki main, Barlicki test_extra) i sam otwiera je w przeglądarce, po jednej karcie na zbiór.

### Opcje

| co chcesz zrobić | komenda |
|---|---|
| inny próg | `.\scripts\podglad.ps1 -Prog 0.7` |
| tylko jeden zbiór | `.\scripts\podglad.ps1 -Zbior barlicki` (`chinese` / `barlicki` / `extra`) |
| inny checkpoint | `.\scripts\podglad.ps1 -Model runs\laptop_test\chinese_resunet3d_varB\checkpoints\best_loss.pt` |
| walidacja zamiast testu | `.\scripts\podglad.ps1 -Split val` |

Opcje można łączyć, np. `.\scripts\podglad.ps1 -Zbior extra -Prog 0.8`.

Domyślny model to `runs\laptop_test\chinese_resunet3d_varB\checkpoints\best_dicef1.pt`. Domyślny próg to 0.5, tak jak w treningu.

### Gdy Windows blokuje skrypt

Komunikat o *execution policy* obchodzisz tak:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\podglad.ps1 -Prog 0.7
```

## Czas działania

- Pierwsze uruchomienie dla danego checkpointu i zbioru odpala model na GPU. Zajmuje to około pół minuty na zbiór.
- Wyniki modelu zapisują się w `preview\cache\`. Każde kolejne uruchomienie, także z innym progiem, tylko rysuje obrazki i trwa kilka sekund.

## Gdzie są wyniki

```
runs\<bieg>\<model>\eval\<zbiór>_<split>_<checkpoint>\
    preview\            próg z treningu (0.5)
        index.html      tabela + opisy + obrazki, to się otwiera w przeglądarce
        <ROI>.png       obrazek jednej nerki
        cache\          zapisane prawdopodobieństwa (wspólne dla wszystkich progów)
    preview_t0.70\      ten sam podgląd dla progu 0.7
```

Przykład: `runs\laptop_test\chinese_resunet3d_varB\eval\barlicki-main_test_best_dicef1\preview\index.html`.

Stronę otworzysz później bez liczenia od nowa:

```powershell
start runs\laptop_test\chinese_resunet3d_varB\eval\chinese_test_best_dicef1\preview\index.html
```

## Jak czytać podgląd

### Góra strony

Podsumowanie całego zbioru:
- kamienie według maski,
- ile model wykrył,
- ile pominął,
- ile zaznaczył fałszywych obiektów,
- ile zdrowych nerek zostało bez fałszywych alarmów.

Pod podsumowaniem jest rozbicie wykrytych kamieni na wielkość: mały < 28 mm³, średni 28–315 mm³, duży > 315 mm³.

### Tabela

Jeden wiersz to jedna nerka. Wiersze są posortowane od najgorszych: najpierw pominięte kamienie, potem liczba fałszywych alarmów, potem Dice. Kolory wierszy:
- czerwony: model pominął kamień,
- pomarańczowy: wszystko wykryte, ale są fałszywe alarmy,
- biały: bez zastrzeżeń.

Kliknięcie nazwy ROI przenosi do opisu tej nerki.

### Opis nerki

- **Kamienie wg maski → wykryte / pominięte**, także w podziale na wielkość.
- **Co zaznaczył model:** ile obiektów leży na kamieniach, a ile jest fałszywych.
- **Dice i objętości:** objętość w masce i objętość zaznaczona przez model.
- **Ocena** słownie.
- **Tabelka obiektów:**
  - `K1, K2…` to kamienie z maski, od największego, a `F1, F2…` to fałszywe obiekty modelu.
  - *Pokrycie* to procent wokseli kamienia, które model zaznaczył.
  - *max p* to największe prawdopodobieństwo modelu w obiekcie.

### Obrazek

- **Na górze:** rzuty MIP całej nerki, osiowy i czołowy, z naniesionymi numerami obiektów.
- **Niżej:** pary wycinków 36×36 mm na warstwie, na której dany obiekt jest największy. Lewy wycinek to samo CT, prawy to CT z nałożoną predykcją.
- **Kolory nałożenia:**
  - żółty: trafienie, czyli model zaznaczył kamień,
  - czerwony: fałszywy alarm,
  - cyjan: część kamienia, którą model pominął.
- **Kolejność wycinków:** pominięte kamienie, fałszywe obiekty, wykryte kamienie. Wycinków jest maksymalnie 8, a pełna lista obiektów jest w `index.html`.

Kamień liczy się jako wykryty, gdy model zaznaczył choć jeden jego woksel. Obiekt fałszywy to obiekt modelu, który nie dotyka żadnego kamienia z maski. Obiekty są liczone z 26-spójnością, tak jak w `scripts/evaluate.py`, więc liczby zgadzają się z `summary.json`.

## Uwagi

- **Próg do pracy dobiera się na walidacji** (`-Split val`), a nie na teście. Zabawa progiem na teście jest w porządku do oglądania. Próg, który trafia do wyników, musi być ustalony bez patrzenia na test, inaczej to wyciek informacji z testu.
- **Podglądy Barlickiego zawierają dane pacjentów.** `runs\` jest w `.gitignore`. Nie wrzucaj tych obrazków do repo ani nigdzie publicznie.

## Bez skryptu PowerShell

`podglad.ps1` to tylko nakładka na skrypt Pythona, który można też odpalić bezpośrednio:

```powershell
.venv\Scripts\python.exe scripts\visualize_predictions.py --checkpoint runs\laptop_test\chinese_resunet3d_varB\checkpoints\best_dicef1.pt --split test --manifest datasets\barlicki\06_zbior_koncowy\main\manifest.json --threshold 0.7 --open
```

Dodatkowe opcje:
- `--max-rois 5`: tylko kilka nerek, do szybkiej próby,
- `--max-tiles 12`: więcej wycinków na nerkę,
- `--out-dir <folder>`: inny folder wyników.

Bez `--manifest` skrypt bierze zbiór, na którym model był uczony.
