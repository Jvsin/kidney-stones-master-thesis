# Plan nauki – pierwsza seria: model 3D, 4 warianty augmentacji, 3 zbiory (Chinese, Barlicki, łączony)

Stan na 2026-12-16. Opis treningu: [nauka_modeli.md](nauka_modeli.md); augmentacje:
[augmentacje.md](augmentacje.md); decyzje: [problemy_trening.md](problemy_trening.md).
Cel tej serii: sprawdzić, że cały łańcuch (trening → zapis → ewaluacja → Comet) działa, i dostać
pierwsze wyniki porównania wariantów. Model 2.5D zostaje w kodzie na później
(`--models unet3plus25d`).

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
python scripts/comet_upload.py --all runs/plan3d                    # wszystkie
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

## 5. Na komputerze treningowym (Linux) – kolejność kroków

> Instalacja środowiska pod Linuksa (skrypt `setup`) zostanie dopisana w następnym kroku – poniżej
> kolejność działań, komendy instalacji uzupełnimy.

1. Sklonować repozytorium:
   `git clone https://github.com/Jvsin/kidney-stones-master-thesis.git && cd kidney-stones-master-thesis`
2. Skopiować dane z pendrive'a **do katalogu repozytorium**, zachowując strukturę – tak, żeby powstały
   `kidney-stones-master-thesis/datasets/chinese/preprocessed_roi_sdt/train/...` itd.:
   ```bash
   rsync -a --info=progress2 /media/$USER/<PENDRIVE>/kidney_data/datasets/ ./datasets/
   ```
   (dane muszą leżeć na dysku komputera, nie na pendrivie – trening czyta je losowo przez wiele godzin).
   Następnie zbudować zbiór łączony (dowiązania, bez dodatkowego miejsca): `python tools/build_combined.py`.
3. Zainstalować środowisko (do uzupełnienia: Python + venv, PyTorch z CUDA, `requirements-train.txt`).
4. Klucz Comet: `cp comet.config.example .comet.config` i wkleić klucz (punkt 3).
5. Kontrola: `python scripts/run_plan.py --check-data` – musi pokazać `[OK ]` dla 4 zbiorów (chinese,
   barlicki, combined, test_extra), GPU i Comet.
6. **Bieg próbny (ok. 10 min)** – sprawdza cały łańcuch z prawdziwym Comet, zanim ruszy 2,5 doby liczenia:
   ```bash
   python scripts/run_plan.py --out-dir runs/test_plan --sources chinese --variants A \
       --train-args --epochs 2 --samples-per-epoch 20 --max-val-rois 5
   ```
   Sprawdzić: w Comet eksperyment `chinese_resunet3d_varA` w projekcie `kidney-master-thesis` z wykresami,
   modelami `best_loss`, `best_dicef1` i `last` oraz metrykami `*_test_best_loss_*`; w `runs/test_plan/chinese_resunet3d_varA/comet_upload.json`
   `"status": "verified"`. Potem eksperyment próbny można usunąć w Comet (lub zostawić z tagiem).
7. Cały plan – w sesji `tmux`, żeby rozłączenie terminala / SSH nie przerwało nauki:
   ```bash
   tmux new -s nauka
   python scripts/run_plan.py --dry-run
   python scripts/run_plan.py
   # odłączenie: Ctrl+B, potem D;   powrót: tmux attach -t nauka
   ```

**Po przerwie** (restart, awaria) – ta sama komenda `python scripts/run_plan.py`: zakończone biegi i
ewaluacje są pomijane, przerwany trening wznawia się z `checkpoints/last.pt` w **tym samym** eksperymencie
Comet. Uwaga: po wznowieniu licznik early stoppingu startuje od zera.

Przydatne opcje `run_plan.py`: `--retries N` (domyślnie 1: trening, który padnie, jest automatycznie
wznawiany z `last.pt` po 60 s), `--sources chinese|barlicki`, `--variants A B ...`, `--num-workers N`
(na Linuksie można więcej, np. liczba rdzeni / 2), `--comet-offline` (bez internetu; archiwa w
`comet_offline/` wysyła się później `comet upload <plik.zip>`), `--no-comet`, `--skip-eval`,
`--summary-only`, `--train-args ...` (dodatkowe argumenty `train.py`).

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
python scripts/run_plan.py --summary-only        # runs/plan3d/plan_results.csv
python scripts/run_plan.py --eval-all-external   # opcja b: cały drugi zbiór (best i last)
python scripts/comet_upload.py --all runs/plan3d --verify-only   # kontrola modeli w Comet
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
