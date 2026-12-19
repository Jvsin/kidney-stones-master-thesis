# Nauka na Linuksie (Ubuntu) – krok po kroku

Komputer na uczelni, nauka bez nadzoru: 12 biegów (3D × A–D × Chinese, Barlicki, łączony) i równolegle
12 biegów 2.5D (sekcja 8b), plan i aktualny stan w [plan_nauki.md](plan_nauki.md) (sekcja 0 – ściągawka). Wszystkie komendy wykonuje się w terminalu (`Ctrl+Alt+T`) jako zwykły
użytkownik – **sudo nie jest potrzebne**, chyba że brakuje sterownika NVIDIA albo `git`.

Dwa skrypty robią całą pracę:

| skrypt | co robi |
|---|---|
| `scripts/setup_linux.sh` | sprawdza GPU, tworzy `.venv`, instaluje PyTorch z CUDA dopasowanym do sterownika, `requirements-train.txt`, testuje GPU, uruchamia testy |
| `scripts/run_linux.sh` | kontrola (`--check`), bieg próbny (`--test`), start planu w tle (`--start`), podgląd (`--status`, `--log`), zatrzymanie (`--stop`) |

---

## 0. Przed wyjazdem (na swoim komputerze)

1. Kod wypchnięty na GitHuba (gałąź `training_17-12-2026-linux` albo scalona do `main`).
2. Dane na pendrive według [INSTRUKCJA_DANYCH.txt](../INSTRUKCJA_DANYCH.txt) (1756 plików `.npy` + 3 manifesty, ok. 6,6 GB).
3. Klucz API Comet pod ręką (comet.com → avatar → API Key), np. w menedżerze haseł. **Nie** zapisywać go
   w repozytorium – jest publiczne.

---

## 1. Rozpoznanie komputera (2 min)

```bash
nvidia-smi                 # karta(y) GPU, pamięć, wersja sterownika i "CUDA Version"
python3 --version          # Python (>= 3.10 – jeśli starszy, skrypt sam pobierze 3.12)
cat /etc/os-release        # wersja Ubuntu
df -h ~                    # wolne miejsce w katalogu domowym (potrzeba ok. 25 GB)
nproc; free -h             # rdzenie CPU i RAM
git --version
```

* `nvidia-smi: command not found` → brak sterownika; administrator: `sudo ubuntu-drivers install` + restart.
* `git: command not found` → `sudo apt install git` (albo administrator).
* Kilka kart GPU → zapamiętać numer wolnej karty (kolumna GPU w `nvidia-smi`), przyda się w kroku 8.
* Mało miejsca w `~` → sklonować repozytorium na inny dysk (np. `/data/$USER/`); wszystko inne
  (`.venv`, dane, wyniki) i tak trafia do katalogu repozytorium.

## 2. Pobranie kodu

```bash
cd ~
git clone -b training_17-12-2026-linux https://github.com/Jvsin/kidney-stones-master-thesis.git
cd kidney-stones-master-thesis
```

(Gdy gałąź zostanie scalona do `main`, wystarczy `git clone` bez `-b ...`. Kolejne razy: `git pull`.)

Wszystkie dalsze komendy – **w katalogu `kidney-stones-master-thesis`**.

## 3. Instalacja środowiska (10–20 min, głównie pobieranie PyTorch ok. 3 GB)

```bash
bash scripts/setup_linux.sh
```

Skrypt kolejno:
1. sprawdza `nvidia-smi` i wersję CUDA obsługiwaną przez sterownik, wolne miejsce;
2. tworzy `.venv` z systemowego Pythona ≥ 3.10; jeśli go nie ma albo brakuje modułu `venv`
   (na Ubuntu pakiet `python3-venv`), instaluje `uv` do `~/.local/bin` i pobiera Pythona 3.12 – bez sudo;
3. instaluje PyTorch z CUDA: próbuje kolejno `cu132`, `cu130`, `cu128`, `cu126` (tylko te, które obsługuje
   sterownik) i zostawia pierwszy, który **naprawdę liczy na GPU** (test konwolucji 3D z AMP);
4. instaluje `requirements-train.txt` (numpy, scipy, matplotlib, pytest, comet_ml);
5. tworzy `.comet.config` z szablonu (z uprawnieniami tylko dla właściciela);
6. uruchamia testy treningowe (powinno być `64 passed`). Pozostałe testy projektu (przygotowanie danych z
   NIfTI/DICOM) potrzebują pełnego `requirements.txt` i na komputerze treningowym ich się nie uruchamia –
   `pytest tests` (wszystkie) zakończy się tam błędami importu `nibabel` / `pydicom`, co jest normalne.

Ponowne uruchomienie samych testów treningowych: `bash scripts/run_linux.sh --tests`.

Skrypt można uruchamiać wielokrotnie – to, co już działa, pomija. Na końcu musi być `[OK ] Gotowe`.

Gdy coś nie wyjdzie:
* „Żaden wariant PyTorch nie działa” → wkleić mi wynik `nvidia-smi`; wymuszenie wersji:
  `TORCH_CUDA=cu128 bash scripts/setup_linux.sh`;
* „Sterownik obsługuje tylko CUDA 11.x / 12.4” → sterownik za stary, potrzebna aktualizacja (administrator);
* od nowa: `rm -rf .venv && bash scripts/setup_linux.sh`.

## 4. Klucz Comet

```bash
nano .comet.config
```

W linii `api_key=WKLEJ_TUTAJ_KLUCZ_API` zamienić `WKLEJ_TUTAJ_KLUCZ_API` na klucz (wklejanie w terminalu:
`Ctrl+Shift+V`), zapisać `Ctrl+O`, `Enter`, wyjść `Ctrl+X`. Pierwsza linia musi zostać `[comet]`.

## 5. Dane z pendrive'a (5–15 min)

```bash
ls /media/$USER/                                   # nazwa pendrive'a
rsync -a --info=progress2 /media/$USER/<NAZWA_PENDRIVE>/kidney_data/datasets/ ./datasets/
find datasets -name "*.npy" | wc -l                # musi być 1756
.venv/bin/python tools/build_combined.py           # zbiór łączony (dowiązania, bez dodatkowego miejsca)
```

Potem pendrive odmontować (ikona w menedżerze plików) i **usunąć z niego dane pacjentów** po powrocie.
Szczegóły: [INSTRUKCJA_DANYCH.txt](../INSTRUKCJA_DANYCH.txt).

## 6. Kontrola (1 min)

```bash
bash scripts/run_linux.sh --check
```

Musi pokazać `[OK ]` dla: chinese, barlicki, combined, test_extra, GPU i Comet, a potem listę 12 biegów
z szacowanym czasem (podany dla laptopa – na karcie uczelnianej zwykle krócej).

## 7. Bieg próbny (ok. 10 min)

```bash
bash scripts/run_linux.sh --test
```

Cały łańcuch na mini-ustawieniach (2 epoki, 20 próbek, 5 ROI walidacji): trening → wysyłka modeli do
Comet z weryfikacją → 9 ewaluacji → tabela. Na końcu musi być `[OK ] Comet: modele zweryfikowane`.
W Comet pojawi się eksperyment `chinese_resunet3d_varA` z tagiem `test` (można go potem usunąć).
Potem: `rm -rf runs/test_plan`.

## 8. Start całego planu

```bash
bash scripts/run_linux.sh --start --autostart
```

* nauka rusza **w tle** – można zamknąć terminal, rozłączyć SSH, zablokować ekran (`Super+L`);
* `--autostart` – wpis w `crontab`: jeśli komputer się zrestartuje (awaria prądu, aktualizacje), po
  3 minutach od startu systemu nauka wznowi się sama od ostatniej epoki (`last.pt`), w tym samym eksperymencie
  Comet; po skończeniu całego planu wpis usuwa się sam;
* skrypt wyłącza automatyczne usypianie (GNOME) i blokuje usypianie na czas nauki (`systemd-inhibit`);
  jeśli wypisze `[UWAGA]` o usypianiu albo o wylogowaniu – zrobić, co każe;
* kilka kart GPU: `bash scripts/run_linux.sh --start --autostart --gpu 1` (numer wolnej karty);
* tylko część planu: `bash scripts/run_linux.sh --start -- --sources chinese` (argumenty `run_plan.py` po `--`).

Sprawdzenie przed wyjściem (po ok. 5 minutach):

```bash
bash scripts/run_linux.sh --status     # "Plan działa", autostart włączony, ostatnie linie, GPU zajęte
```

W `--status` powinny być linie `epoch 0 [125/500] ...`, a GPU w `nvidia-smi` – zajęte w kilkudziesięciu %
i kilka GB pamięci. **Nie wyłączać komputera.** Wylogowanie jest bezpieczne (chyba że `--start` ostrzegł inaczej),
ale najprościej tylko zablokować ekran.

## 8b. Model 2.5D równolegle z 3D (opcjonalnie)

Plan 3D nie wykorzystuje całej karty (RTX 4070 12 GB: ok. 2,7 GB pamięci, GPU skacze 50–100%), więc obok
można uczyć model 2.5D (U-Net3+). To **osobny plan**: te same 12 treningów (Chinese, Barlicki, łączony ×
warianty A–D), wyniki w `runs/plan25d/`, tag Comet `plan25d`, własny log `runs/run_linux_25d.log`, własna
blokada i autostart. Planu 3D nie trzeba zatrzymywać.

```bash
git pull                                              # bezpieczne przy działającym planie 3D (patrz niżej)
bash scripts/run_linux.sh --check --plan 25d          # kontrola + podgląd 12 biegów 2.5D
bash scripts/run_linux.sh --test --plan 25d           # bieg próbny: Barlicki, wariant C, 1 epoka + ewaluacje (ok. 15 min)
rm -rf runs/test_plan25d
bash scripts/run_linux.sh --start --plan 25d --autostart
bash scripts/run_linux.sh --status --plan 25d         # --log --plan 25d, --stop --plan 25d analogicznie
```

Każda komenda **bez** `--plan 25d` dotyczy planu 3D, tak jak dotąd.

* **Pamięć GPU:** 2.5D w najcięższym wariancie C zajmuje ok. 5,3 GB (zmierzone), razem z 3D ok. 8 z 12 GB.
* **Czas:** epoka 2.5D ma 4000 warstw = 500 kroków, tyle co w 3D (decyzja D18), ale walidacja całych
  wolumenów warstwa po warstwie jest wolniejsza. Najgorszy przypadek (200 epok, czasy z laptopa RTX 5070):
  Chinese 11 h (C: 18 h), Barlicki 9 h (C: 16 h), łączony 13 h (C: 20 h), razem ok. 153 h (6,4 doby).
  4070 jest szybsza (3D: 40 s zamiast ~85 s na epokę), ale karta jest dzielona z 3D – rzeczywiste tempo
  widać w `--status --plan 25d` po pierwszym biegu (`tempo ... × tabeli`). Early stopping zwykle skraca biegi.
* **Procesor:** każdy plan dostaje domyślnie `--num-workers` = rdzenie / 2 (maks. 8). Jeśli w `htop`
  wszystkie rdzenie stoją na 100%, zmniejszyć dla 2.5D: `--start --plan 25d --autostart -- --num-workers 4`.
* **RAM:** jeśli komputer ma zapas (≥ 32 GB), `-- --preload-25d` wczytuje zbiór treningowy 2.5D do pamięci
  i odciąża dysk.
* `git pull` przy działającym planie 3D jest bezpieczny: działające procesy mają już wczytany swój kod,
  a zmiana dotyczy tylko `run_linux.sh` i `run_plan.py` (nowe treningi 3D uruchamiają te same, niezmienione
  `train.py` / `trainer.py`).

## 9. Obserwacja zdalnie

* **Comet**: https://www.comet.com/jvsin/kidney-master-thesis – tag `plan3d`; wykresy co 2 epoki, modele
  `best_loss` / `best_dicef1` przy każdej poprawie, po biegu `last` i metryki testowe.
  Na koniec planu eksperyment `plan3d_summary` z tabelą `plan_results.csv`.
* Na miejscu: `bash scripts/run_linux.sh --log` (podgląd na żywo, `Ctrl+C` kończy tylko podgląd).
  Pliki: `runs/run_linux.log` (konsola całego planu), `runs/plan3d/<bieg>/history.csv`, `.../logs/train.log`.

## 10. Gdy coś pójdzie nie tak

| sytuacja | co się dzieje / co zrobić |
|---|---|
| bieg padnie (np. błąd CUDA) | `run_plan.py` sam wznawia go raz z `last.pt` po 60 s; jeśli znowu padnie – przechodzi do kolejnego biegu, lista nieudanych na końcu logu |
| restart komputera | z `--autostart` – wznowienie samo; bez – `bash scripts/run_linux.sh --start` |
| trzeba zatrzymać | `bash scripts/run_linux.sh --stop`; wznowienie: `--start` (zakończone biegi są pomijane, przerwany wznawia się z `last.pt`) |
| brak internetu | trening liczy dalej, Comet dośle dane później; przy dłuższej awarii: `.venv/bin/python scripts/comet_upload.py runs/plan3d/<bieg>` |
| „modele w Comet NIEPOTWIERDZONE” | `.venv/bin/python scripts/comet_upload.py runs/plan3d/<bieg>` |
| kod zaktualizowany na GitHubie | `bash scripts/run_linux.sh --stop`, `git pull`, `bash scripts/run_linux.sh --start --autostart` |

Uwaga: po wznowieniu licznik early stoppingu startuje od zera (bieg może trwać trochę dłużej).

## 11. Po zakończeniu planu

W logu: `===== ... koniec planu: kod 0` (kod różny od 0 = któryś bieg / ewaluacja nieudane – lista wyżej w logu).

```bash
.venv/bin/python scripts/comet_upload.py --all runs/plan3d --verify-only   # wszystkie modele w Comet potwierdzone
.venv/bin/python scripts/run_plan.py --summary-only                         # runs/plan3d/plan_results.csv
.venv/bin/python scripts/run_plan.py --summary-only --models unet3plus25d   # runs/plan25d/plan_results.csv (plan 2.5D)
```

Wyniki na swój komputer: modele i metryki są w Comet; całość (`runs/plan3d/`, ok. 2,5 GB z checkpointami)
można skopiować na pendrive: `rsync -a runs/plan3d/ /media/$USER/<PENDRIVE>/plan3d/`.

**Na koniec usunąć dane pacjentów z komputera uczelnianego:**

```bash
rm -rf datasets/barlicki datasets/combined
bash scripts/run_linux.sh --no-autostart       # na wszelki wypadek
bash scripts/run_linux.sh --no-autostart --plan 25d
```
