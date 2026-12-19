# Plan nauki – pierwsza seria: modele 3D i 2.5D, 4 warianty augmentacji, 3 zbiory (Chinese, Barlicki, łączony)

Stan na 2026-12-17. Opis treningu: [nauka_modeli.md](nauka_modeli.md); augmentacje:
[augmentacje.md](augmentacje.md); decyzje: [problemy_trening.md](problemy_trening.md); instalacja i
komendy na Linuksie: [instalacja_linux.md](instalacja_linux.md).
Cel tej serii: sprawdzić, że cały łańcuch (trening → zapis → ewaluacja → Comet) działa, i dostać
pierwsze wyniki porównania wariantów i obu modeli.

---

## 0. Gdzie jesteśmy (ściągawka)

**Na komputerze uczelnianym (RTX 4070, 12 GB) działają DWA niezależne plany na jednej karcie:**

| | plan 3D | plan 2.5D |
|---|---|---|
| model | 3D Res U-Net | 2.5D U-Net3+ |
| biegi | 12: Chinese, Barlicki, łączony × A–D | te same 12 |
| wyniki | `runs/plan3d/` | `runs/plan25d/` |
| log konsoli | `runs/run_linux.log` | `runs/run_linux_25d.log` |
| tag Comet | `plan3d` | `plan25d` |
| stan | `bash scripts/run_linux.sh --status` | `bash scripts/run_linux.sh --status --plan 25d` |
| podgląd na żywo | `--log` | `--log --plan 25d` |
| zatrzymanie | `--stop` | `--stop --plan 25d` |
| epoka | 1000 patchy, 500 kroków | 4000 warstw, 500 kroków (D18) |

**Historia uruchomienia (2026-12-17):**

1. Plan 3D wystartował sam: ok. 40 s na epokę, GPU 50–100%, 2,7 GB z 12 GB.
2. Obok uruchomiony plan 2.5D, najpierw ze starą, długą epoką (Chinese 12 690 warstw, cały plan do ~13,5 doby).
3. Decyzja D18: epoka 2.5D = 4000 warstw (ten sam budżet 100 tys. kroków co 3D). Commit `c67716c` na gałęzi
   `training_17-12-2026-linux`. **Plan 2.5D trzeba zatrzymać i uruchomić od nowa** (stary bieg nie nadaje się do
   wznowienia, bo ma inne ustawienia):
   ```bash
   bash scripts/run_linux.sh --stop --plan 25d
   rm -rf runs/plan25d
   git pull
   bash scripts/run_linux.sh --start --plan 25d --autostart
   bash scripts/run_linux.sh --status --plan 25d     # w logu: train_items=4000 i [125/500]
   ```
   W Comet usunąć eksperyment `chinese_unet3plus25d_varA` z przerwanego biegu.
4. Przy wspólnej karcie epoka 3D trwa ok. **100 s** (sama: 40 s).

**Kiedy wyniki (plan 3D, 100 s / epokę, najgorszy przypadek 200 epok):** pierwszy bieg ~6 h, cztery biegi
Chinese ~27 h, Chinese + Barlicki ~55 h, cały plan ~87 h (~3,6 doby). Plan 2.5D: najgorszy przypadek ~153 h
(czasy z laptopa; na 4070 szybciej, ale karta dzielona). Aktualne przewidywanie podaje sam plan:
`grep "########" runs/run_linux.log | tail -1` (dla 2.5D: `runs/run_linux_25d.log`).

**Do pracy:** czasy epok z biegów równoległych są zawyżone przez wspólną kartę – nie porównywać na ich
podstawie szybkości modeli; czas treningu / inferencji mierzyć osobno, gdy na karcie działa jeden model.
Wyników (Dice, wykrywalność) równoległość nie zmienia.

**Podgląd tego, co zaznacza wyuczony model** (na swoim komputerze, Windows): [podglad_predykcji.md](podglad_predykcji.md).

---

## 1. Schemat

**12 treningów** = 3D Res U-Net × warianty A, B, C, D × 3 zbiory źródłowe. Kolejność: najpierw Chinese,
potem Barlicki, na końcu **zbiór łączony** (Chinese + Barlicki).

| Nr | Bieg (katalog) | Trening + walidacja | Ewaluacja `best_loss`, `best_dicef1`, `last` | Maks. czas |
|---:|---|---|---|---:|
| 1 | `chinese_resunet3d_varA` | Chinese `train` / `val` | Chinese `test`, Barlicki `test`, `test_extra` | 6 h |
| 2 | `chinese_resunet3d_varB` | jw. | jw. | 6 h |
| 3 | `chinese_resunet3d_varC` | jw. | jw. | 11 h |
| 4 | `chinese_resunet3d_varD` | jw. | jw. | 6 h |
| 5 | `barlicki_resunet3d_varA` | Barlicki `train` / `val` | Barlicki `test`, Chinese `test`, `test_extra` | 6 h |
| 6 | `barlicki_resunet3d_varB` | jw. | jw. | 6 h |
| 7 | `barlicki_resunet3d_varC` | jw. | jw. | 11 h |
| 8 | `barlicki_resunet3d_varD` | jw. | jw. | 6 h |
| 9 | `combined_resunet3d_varA` | łączony `train` / `val` (607 / 126 ROI) | łączony `test` + osobno Chinese `test` i Barlicki `test` + `test_extra` | 7 h |
| 10 | `combined_resunet3d_varB` | jw. | jw. | 7 h |
| 11 | `combined_resunet3d_varC` | jw. | jw. | 12 h |
| 12 | `combined_resunet3d_varD` | jw. | jw. | 7 h |
| | **razem (najgorszy przypadek, 200 epok)** | | **120 ewaluacji** | **ok. 93 h (3,9 doby)** |

**Zbiór łączony** (decyzja 2026-12-16, `tools/build_combined.py`): podział = **suma istniejących
podziałów** – `train` = Chinese train + Barlicki train, `val` = suma val, `test` = suma test. Daje
314 / 67 / 68 pacjentów (70 / 15 / 15%), każda klasa wielkości kamienia (brak / mały / średni / duży)
rozłożona 68–71% / 13–17% / 14–17%, pacjenci rozłączni między zbiorami (brak przecieku). Dzięki temu
test łączony to dokładnie ci sami pacjenci co Chinese test + Barlicki test: wszystkie 12 modeli
porównujemy na identycznych pacjentach, a żaden pacjent testowy modeli z jednego zbioru nie trafia do
treningu modelu łączonego. Modele łączone oceniamy wyłącznie na danych testowych (test łączony, jego dwie
części osobno, `test_extra`). Pliki to twarde dowiązania do istniejących `.npy` – bez dodatkowego miejsca
na dysku.

### Plan 2.5D (drugi, równoległy)

Te same 12 biegów dla 2.5D U-Net3+ (`chinese_unet3plus25d_varA` ... `combined_unet3plus25d_varD`), te same
zasady (dwa najlepsze modele, 200 epok, early stopping, ewaluacje), wyniki w `runs/plan25d/`, tag Comet
`plan25d`. Uruchamiany przez `run_linux.sh --plan 25d` (sekcja 8b w [instalacja_linux.md](instalacja_linux.md)).
Epoka = 4000 warstw losowanych co epokę (1600 z kamieniem + 2400 bez) = 500 kroków jak w 3D – decyzja D18,
uzasadnienie w [nauka_modeli.md](nauka_modeli.md) sekcja 3.

| zbiór | A, B, D (każdy) | C | czas 4 biegów |
|---|---:|---:|---:|
| Chinese | 11 h | 18 h | 51 h |
| Barlicki | 9 h | 16 h | 43 h |
| łączony | 13 h | 20 h | 59 h |
| **razem** | | | **ok. 153 h (6,4 doby)** |

Czasy: najgorszy przypadek (200 epok), zmierzone na laptopie RTX 5070 (trening 2,2 min / epokę + walidacja);
`python scripts/run_plan.py --models unet3plus25d --dry-run` pokazuje plan i czasy.

Czasy zmierzone na RTX 5070 Laptop (8 GB); early stopping zwykle je skraca, mocniejsze GPU też.

Zasady (bez zmian względem ustaleń):

* **dwa najlepsze modele z jednego treningu** (decyzja P5), oba wybierane wyłącznie na `val` **zbioru
  źródłowego**: `best_loss.pt` – najniższy `val_loss` (Art. 3); `best_dicef1.pt` – najwyższe
  `val_dice_f1 = ½ · (val_dice + F1 obiektowe)` (czułe na małe kamienie i fałszywe alarmy); drugi zbiór
  niczego nie wybiera ani nie stroi;
* maks. 200 epok; **early stopping** tylko gdy **żadne** z dwóch kryteriów nie poprawi się przez
  50 walidacji (100 epok) – bezpiecznik na wypadek naprawdę stojącego treningu (D12);
* po treningu: test we własnej domenie, test drugiego zbioru (dodatkowe sprawdzenie), `test_extra`
  (5 mm) – każdy dla `best_loss.pt`, `best_dicef1.pt` i `last.pt`;
* ocena na **całym** drugim zbiorze (opcja b) – dopiero po wszystkich treningach (punkt 7).

---

## 2. Co zapisuje każdy bieg

```
runs/plan3d/chinese_resunet3d_varA/
├── checkpoints/
│   ├── best_loss.pt     epoka z najniższym val_loss (wagi + optymalizator, ~135 MB)
│   ├── best_dicef1.pt   epoka z najwyższym val_dice_f1 (~135 MB)
│   │                    oba do Comet po każdej swojej poprawie, nadpisują poprzednią wersję
│   └── last.pt          ostatnia epoka (~135 MB) – do Comet jako „last” po zakończeniu treningu;
│                        służy też do wznawiania
├── eval/
│   ├── chinese_test_best_loss/     summary.json + per_roi_metrics.csv
│   ├── chinese_test_best_dicef1/
│   ├── chinese_test_last/
│   ├── barlicki-main_test_best_loss/   (dodatkowe sprawdzenie na drugim zbiorze)
│   ├── barlicki-main_test_best_dicef1/
│   ├── barlicki-main_test_last/
│   ├── barlicki-test_extra_test_best_loss/, ..._best_dicef1/
│   ├── (modele łączone dodatkowo: combined_test_best_loss/, ...)
│   └── barlicki-test_extra_test_last/
├── logs/train.log, logs/eval.log   pełny zapis z konsoli
├── history.csv                     strata i metryki walidacji co epokę / co 2 epoki
├── config.json                     wszystkie ustawienia (dla D: wylosowane koszyki)
├── env.txt                         komputer, GPU, Python, torch, commit Gita, lista pakietów
├── comet_experiment.json           klucz i adres eksperymentu w Comet
├── comet_upload.json               wynik weryfikacji wysłanych modeli („status”: „verified”)
├── bucket_augment.json             (tylko wariant D) koszyki, tablica Q, historia przełączeń
└── plan_done.json                  znacznik zakończenia (czas, status Comet)
runs/plan3d/plan_results.csv        wszystkie ewaluacje w jednej tabeli
```

`summary.json` zawiera: Dice / IoU / precyzję / czułość (średnio po nerkach z kamieniem i globalnie,
z 95% przedziałami bootstrap po pacjentach), podział na małe / średnie / duże kamienie, metryki
obiektowe (wykrycie kamieni, fałszywe alarmy, swoistość dla zdrowych nerek; spójność 26).
`per_roi_metrics.csv` – te same liczby dla każdej nerki (do późniejszych analiz, np. weak / tomograf /
grubość warstwy). **Opis wszystkich metryk i jak je czytać: [metryki.md](metryki.md).**

---

## 3. Comet

Workspace `jvsin`, projekt `kidney-master-thesis`. Jeden trening = jeden eksperyment.

| Co | Gdzie w Comet |
|---|---|
| nazwa biegu (`chinese_resunet3d_varA`) i tagi: zbiór, model, wariant, `plan3d` | lista eksperymentów – filtrowanie / grupowanie po tagach |
| wszystkie ustawienia + augmentacja | Hyperparameters |
| komputer, GPU, commit, liczba parametrów, `best_epoch`, `best_val_loss` | Other |
| strata treningowa, `val_loss`, `val_dice`, czułości, fałszywe alarmy, lr, czas epoki (oś = epoka); C: `train_consistency`; D: `aug_bucket`, `aug_reward` | Charts / Metrics |
| obciążenie GPU, pamięć (automatycznie) | System Metrics |
| wyniki ewaluacji z prefiksem `<zbiór>_test_<best_loss|best_dicef1|last>_`, np. `chinese_test_best_loss_dice_pos_mean`, `barlicki-main_test_best_dicef1_obj_object_f1`, `chinese_test_last_small_object_recall` (ok. 300 metryk na bieg) | Metrics (porównywanie biegów w tabeli projektu: dodać kolumny z tymi nazwami) |
| `summary.json`, `per_roi_metrics.csv` każdej ewaluacji, `history.csv`, `config.json`, `bucket_augment.json` (D) | Assets (`eval/<prefiks>/...`) |
| modele **`best_loss`** i **`best_dicef1`** – pełne pliki, każdy wysyłany po swojej nowej najlepszej epoce, **nadpisuje** poprzednią wersję; metadane: epoka, kryterium i jego wartość, rozmiar, SHA-256 | Models |
| model **`last`** – pełny `last.pt`, wysyłany po zakończeniu treningu | Models |

**Walidacja wysyłki:** na końcu treningu skrypt czeka na zakończenie wysyłania i przez API Comet sprawdza,
czy oba modele są na serwerze z rozmiarem zgodnym z plikiem lokalnym. Wynik zapisuje w
`comet_upload.json` (`"status": "verified"`). Błąd Comet (np. brak internetu) **nie przerywa treningu** –
pliki lokalne zostają, a plan wypisze ostrzeżenie; wysyłkę ponawia się później:

```bash
python scripts/comet_upload.py runs/plan3d/chinese_resunet3d_varA   # jeden bieg
.venv/bin/python scripts/comet_upload.py --all runs/plan3d                    # wszystkie
```

**Pobranie modeli na swój komputer:** Comet → projekt → eksperyment → zakładka *Models* → `best` / `last`
→ Download (`best_loss`, `best_dicef1`, `last`). Pliki czyta `scripts/evaluate.py` bez żadnych zmian.

**Klucz API** – tylko lokalnie, nigdy w Gicie (repozytorium jest publiczne):

```bash
cp comet.config.example .comet.config     # w katalogu repozytorium; .comet.config jest w .gitignore
nano .comet.config                        # wklej klucz w miejsce WKLEJ_TUTAJ_KLUCZ_API
```

(klucz: comet.com → avatar → *API Key*). Alternatywa: `export COMET_API_KEY=...`.

---

## 4. Przygotowanie danych na pendrive (na tym komputerze)

Skrócona instrukcja krok po kroku (Windows → pendrive → Linux): [INSTRUKCJA_DANYCH.txt](../INSTRUKCJA_DANYCH.txt).

### Co NIE jest w Gicie i trzeba skopiować

W Gicie są: kod, dokumentacja i manifest zbioru Chinese. **Nie ma** plików `.npy` (obrazy i maski ROI)
ani niczego ze zbioru Barlicki. Do nauki potrzebne są dokładnie te katalogi:

| Katalog (względem repozytorium) | Zawartość | Rozmiar |
|---|---|---:|
| `datasets/chinese/preprocessed_roi_sdt/train/` | ROI Chinese – trening | 2,7 GB |
| `datasets/chinese/preprocessed_roi_sdt/val/` | walidacja | 0,56 GB |
| `datasets/chinese/preprocessed_roi_sdt/test/` | test | 0,57 GB |
| `datasets/chinese/preprocessed_roi_sdt/manifest.json` | (jest też w Gicie – kopiować dla pewności) | <1 MB |
| `datasets/barlicki/06_zbior_koncowy/main/` (`manifest.json`, `train/`, `val/`, `test/`) | Barlicki – podział `main` | 2,7 GB |
| `datasets/barlicki/06_zbior_koncowy/test_extra/` (`manifest.json`, `test/`) | Barlicki – warstwa 5 mm | 89 MB |
| | **razem** | **ok. 6,6 GB** |

**Nie kopiować** (niepotrzebne do nauki): `debug_nifti/`, `masks_backup_*`, `masks_backup_sdt_scirpt/`,
`scanner_lightspeed/`, `patient_splits.json`, `eksport_raport.csv`, etapy Barlickiego 00–05, `preprocessed_ras/`,
`preprocessed_roi/`, `part1–5/`, zbiór ICZMP, `runs/`, `.venv/`.

### Kopiowanie na pendrive (Windows, PowerShell w katalogu repozytorium)

Pendrive sformatowany jako **exFAT** (czyta go Windows i Linux). Zakładając, że pendrive to `E:`:

```powershell
$dst = "E:\kidney_data"
robocopy datasets\chinese\preprocessed_roi_sdt "$dst\datasets\chinese\preprocessed_roi_sdt" manifest.json
robocopy datasets\chinese\preprocessed_roi_sdt\train "$dst\datasets\chinese\preprocessed_roi_sdt\train" /E
robocopy datasets\chinese\preprocessed_roi_sdt\val   "$dst\datasets\chinese\preprocessed_roi_sdt\val"   /E
robocopy datasets\chinese\preprocessed_roi_sdt\test  "$dst\datasets\chinese\preprocessed_roi_sdt\test"  /E
robocopy datasets\barlicki\06_zbior_koncowy\main       "$dst\datasets\barlicki\06_zbior_koncowy\main"       /E
robocopy datasets\barlicki\06_zbior_koncowy\test_extra "$dst\datasets\barlicki\06_zbior_koncowy\test_extra" /E
```

Kontrola: na pendrive powinno być **1 756 plików `.npy`** (Chinese 990 + Barlicki main 742 + test_extra
24):

```powershell
(Get-ChildItem -Recurse "$dst\datasets" -Filter *.npy).Count
```

**Dane Barlickiego to dane pacjentów** – pendrive przechowywać bezpiecznie (najlepiej zaszyfrowany,
np. BitLocker To Go, albo spakować `7z` z hasłem AES-256), po skopiowaniu na komputer treningowy dane z
pendrive'a usunąć, a po zakończeniu nauki usunąć je też z komputera treningowego.

### Kod

Przed wyjazdem: zatwierdzić i wypchnąć zmiany do GitHuba (`git add`, `git commit`, `git push`) –
na komputerze treningowym repozytorium zostanie sklonowane. Sprawdzić przed `git add`, że nie dodaje
się nic z `datasets/barlicki/` ani `.comet.config`.

---

## 5. Na komputerze treningowym (Linux)

**Pełna instrukcja krok po kroku: [instalacja_linux.md](instalacja_linux.md).** W skrócie (w katalogu repozytorium):

```bash
git clone -b training_17-12-2026-linux https://github.com/Jvsin/kidney-stones-master-thesis.git
cd kidney-stones-master-thesis
bash scripts/setup_linux.sh                       # .venv + PyTorch z CUDA + requirements-train.txt + testy
nano .comet.config                                # wkleić klucz API
rsync -a --info=progress2 /media/$USER/<PENDRIVE>/kidney_data/datasets/ ./datasets/
.venv/bin/python tools/build_combined.py          # zbiór łączony
bash scripts/run_linux.sh --check                 # dane, GPU, Comet, podgląd 12 biegów
bash scripts/run_linux.sh --test                  # bieg próbny ok. 10 min
bash scripts/run_linux.sh --start --autostart     # cały plan w tle, wznowienie po restarcie
bash scripts/run_linux.sh --status                # stan; --log podgląd, --stop zatrzymanie
```

**Po przerwie** (restart, awaria) – z `--autostart` wznowienie samo, bez niego `bash scripts/run_linux.sh --start`:
zakończone biegi i ewaluacje są pomijane, przerwany trening wznawia się z `checkpoints/last.pt` w **tym samym**
eksperymencie Comet. Checkpointy zapisywane są atomowo (plik tymczasowy + podmiana), więc przerwanie w trakcie
zapisu nie uszkadza `last.pt`. Uwaga: po wznowieniu licznik early stoppingu startuje od zera.

Przydatne opcje `run_plan.py` (po `--` w `run_linux.sh --start -- ...`): `--retries N` (domyślnie 1: trening,
który padnie, jest automatycznie wznawiany z `last.pt` po 60 s), `--sources chinese|barlicki|combined`,
`--variants A B ...`, `--num-workers N` (`run_linux.sh` ustawia liczbę rdzeni / 2, maks. 8), `--comet-offline`
(bez internetu; archiwa w `comet_offline/` wysyła się później `comet upload <plik.zip>`), `--no-comet`,
`--skip-eval`, `--summary-only`, `--train-args ...` (dodatkowe argumenty `train.py`).

---

## 6. Co obserwować w trakcie (Comet albo `history.csv`)

* `val_loss` spada i się wypłaszcza; nagłe skoki – podejrzane (mała walidacja Barlicki, w D – zmiana koszyka);
* `val_loss` i `val_dice_f1` – w których epokach wypadają ich najlepsze wartości (Comet → Other:
  `best_loss_epoch`, `best_dicef1_epoch`); duża różnica = kryteria wybierają różne modele;
* C: `train_consistency` (zwykle 1–6% straty); D: `aug_bucket`, `aug_reward`;
* „Non-finite loss” / „CUDA out of memory” – bieg kończy się błędem, plan idzie dalej (lista nieudanych na
  końcu); po poprawce ta sama komenda;
* ostrzeżenie „modele w Comet NIEPOTWIERDZONE” – `python scripts/comet_upload.py <katalog biegu>`.

---

## 7. Po wszystkich treningach

```bash
.venv/bin/python scripts/run_plan.py --summary-only        # runs/plan3d/plan_results.csv
.venv/bin/python scripts/run_plan.py --summary-only --models unet3plus25d   # runs/plan25d/plan_results.csv
.venv/bin/python scripts/run_plan.py --eval-all-external   # opcja b: cały drugi zbiór (best i last)
.venv/bin/python scripts/comet_upload.py --all runs/plan3d --verify-only   # kontrola modeli w Comet
```

Na komputer główny: modele z Comet (zakładka Models) albo cały `runs/plan3d/` (ok. 2,5 GB z checkpointami).

---

## 8. Ryzyka tej serii

| Ryzyko | Kierunek | Co zrobić |
|---|---|---|
| 4,5× mniej wokseli kamienia w Barlicki `train`, małe kamienie, hiperparametry próbkowania dobrane na Chinese | Barlicki → Chinese | obserwować krzywe; opisać w pracy |
| mała walidacja Barlicki (52 ROI) – „przypadkowa” najlepsza epoka | Barlicki | porównanie `best_loss` / `best_dicef1` / `last` (wszystkie oceniane) |
| mało dużych kamieni w Barlicki `train` (28% vs 63%) | Barlicki → Chinese | Dice dużych kamieni osobno |
| małe, rozmyte kamienie (weak), zwapnienia naczyń | Chinese → Barlicki | czułość obiektowa małych kamieni, FP na zdrowych nerkach |
| różny styl masek (SDT vs próg 130 HU) | oba | obok Dice metryki obiektowe |
| jeden trening na wariant | oba | przedziały ufności; ewentualnie kolejne ziarna później |
| brak internetu / błąd Comet | – | trening idzie dalej; `scripts/comet_upload.py` po fakcie |
| dwa plany na jednej karcie: 3D zwalnia z 40 do ~100 s / epokę; przy braku pamięci GPU bieg pada | oba | 2.5D C zajmuje ok. 5,3 GB + 3D ok. 2,7 GB z 12 GB; „CUDA out of memory” w logu → zatrzymać 2.5D (`--stop --plan 25d`), wznowić po końcu 3D |
