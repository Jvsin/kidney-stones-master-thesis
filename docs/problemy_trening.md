# Problemy i decyzje przed nauką modeli

Lista problemów z analizy z 2026-12-15 (kod `src/`, `scripts/`, artykuły w `articles/`).
Odhaczamy po kolei. Przy każdym punkcie: źródło (artykuł albo własna uwaga), decyzja, stan.

**Stany:** `[ ]` otwarte · `[~]` w trakcie · `[x]` zrobione · `[-]` odrzucone (z powodem)

---

## A. Decyzje do podjęcia (blokują implementację)

| # | Pytanie | Opcje / rekomendacja | Źródło | Decyzja | Stan |
|---|---|---|---|---|---|
| D1 | Protokół eksperymentu | Trening tylko na Chinese, Barlicki (+ ICZMP) jako test domeny docelowej, wybór modelu na `val` Chinese; czy dodatkowo treningi na Barlicki `main` / `scanner_lightspeed`? | Art. 15 Sec. IV-A (single-source DG) | **Zdecydowane 2026-12-16:** pierwsza seria – tylko model 3D, warianty A–D, najpierw Chinese, potem Barlicki (8 treningów). Trening + najlepsze modele / early stopping na zbiorze źródłowym; ewaluacja `best_loss.pt`, `best_dicef1.pt` i `last.pt` na teście własnym, teście drugiego zbioru i `test_extra`; ocena na całym drugim zbiorze (`--split all`) po wszystkich treningach. `docs/plan_nauki.md` | [x] |
| D2 | Wariant C = B + GIN/IPA czy sam GIN/IPA? | Rekomendacja: B + GIN/IPA (w Art. 15 klasyczne augmentacje były zawsze włączone) | Art. 15 Sec. IV-A | **C = B + GIN/IPA** (decyzja 2026-12-15: dodatkowe przykłady, zgodnie z Art. 15 Sec. IV-A); `--no-c-classic` tylko jako ablacja | [x] |
| D3 | Normalizacja dla wszystkich wariantów | `minmax` (obecnie) albo `zscore_global` (Art. 15); nie zmieniać tylko dla C | Art. 3 Sec. 3.2.1, Art. 15 Sec. IV-A | **`minmax` dla wszystkich wariantów** (2026-12-15). `zscore_global` – opcja ablacyjna (`--norm-mode zscore_global`); przed jej użyciem przy ocenie na innym zbiorze naprawić P3 | [x] |
| D4 | Zakres Wariantu B | Propozycja: odbicie X, obrót ±10°, skala 0,9–1,1, opcjonalnie elastyczna, jasność/kontrast/gamma/szum/rozmycie; zakresy przeskalowane do okna [-200, 1000] | Art. 15 Sec. IV-A, Art. 8 Tab. I, Art. 3 Sec. 3.1.5, Art. 4, Art. 2 Sec. III-E | Przyjęte tymczasowo (do potwierdzenia): zakresy z `docs/augmentacje.md` pkt 5 | [~] |
| D5 | Symulacja grubej warstwy (rozmycie / obniżenie rozdzielczości w Z) w B | Nie z artykułów (pomysł z nnU-Net); celuje w główną różnicę zbiorów (Barlicki: 87% warstw 2,5 mm) | własna | Przyjęte tymczasowo (do potwierdzenia): zaimplementowane, domyślnie wyłączone (`--lowres-prob 0`) | [~] |
| D6 | Sposób implementacji augmentacji | Własny kod torch na GPU (cały batch) albo MONAI (nowa zależność) | Art. 15 Sec. III-B (GIN na GPU); Art. 8 (MONAI) | Własny kod torch na GPU (bez MONAI) | [x] |
| D7 | GIN w 3D i 2.5D | 3D: własne rozszerzenie na Conv3d + siatka IPA 3D. 2.5D: ta sama 1-kanałowa transformacja na każdą warstwę (rekomendacja) albo mieszanie kanałów 3→3 | Art. 15 (tylko 2D); rozszerzenie własne | **Zatwierdzone** (2026-12-15): 3D – Conv3d + mapa IPA 3D; 2.5D – jedna sieć GIN na 3 warstwy, wspólna mapa IPA. Zagrożenia do opisu w pracy: `docs/augmentacje.md` 6.4 | [x] |
| D8 | Wariant D (BucketAugment): kiedy i jakie K | Po B i C; K (co ile epok walidacja) do ustalenia – artykuł go nie podaje | Art. 8 Alg. 1 | Przyjęte tymczasowo (do potwierdzenia): zaimplementowane; K = `--val-every` | [~] |
| D9 | Ensembling model zwykły + model GIN/IPA | Opcja ewaluacji albo pominąć | Art. 15 Sec. IV-E | | [ ] |
| D10 | Rozmiar jąder GIN (Wariant C) | Wybrano **1**. Odłożone opcje: {1, 3} tylko w 2.5D; {1, 3} wszędzie (ablacja); strażnik kontrastu; jądra 1×3×3 w 3D – szczegóły i liczby w `docs/augmentacje.md` 6.5 | Art. 15 Sec. III-B („małe pola recepcyjne”); pomiar własny | Jądro 1 (decyzja użytkownika 2026-12-15) | [x] |
| D11 | Batch Wariantu C w 2.5D (8 obrazów × 2 widoki) vs batch 16 w A/B/D | Rekomendacja: C z akumulacją gradientu × 2 (`--grad-accum-steps 2`) → tyle samo aktualizacji wag i różnych obrazów na aktualizację co A/B; alternatywa: batch 8 dla wszystkich wariantów 2.5D. W 3D problem nie występuje (batch 2 = 2 różne patche we wszystkich wariantach) | własna analiza 2026-12-15 | **Batch 8 w 2.5D dla wszystkich wariantów** (2026-12-15): warianty mają się różnić tylko augmentacją; akumulacja gradientu odrzucona. Czas epoki A: 6,3 vs 6,2 min. 3D: batch 2 wszędzie | [x] |
| D12 | Liczba epok | **Ta sama liczba epok dla wszystkich wariantów + early stopping** (decyzja wstępna 2026-12-15). Do ustalenia: patience (propozycja: walidacja co 2 epoki, patience 15 rund = 30 epok) i metryka (zależy od P5) | własna | **Zmienione 2026-12-16:** maks. 200 epok dla wszystkich; walidacja co 2 epoki; **early stopping tylko jako bezpiecznik: 50 walidacji (100 epok) bez poprawy ŻADNEGO z kryteriów (`val_loss`, `val_dice_f1`)** – wcześniej 15 rund. Powód: harmonogram cosine najlepiej działa w pełnym przebiegu, szum walidacji Barlicki mógłby zatrzymać trening przedwcześnie, a czas (~60 h) nie jest ograniczeniem | [x] |
| D13 | Waga KL w Wariancie C (λ) | Propozycja: **10** (Art. 15). Pomiar 2026-12-15 (3D, 6 krótkich epok): 10·KL to 1–3% całej straty → KL nie dominuje i nie ściąga sieci do „samego tła”; ryzyko odwrotne – człon może być za słaby przy małych kamieniach. Monitorować `train_consistency`; alternatywy w `docs/augmentacje.md` 6.3 | Art. 15 Sec. III-D; pomiar własny | **λ = 10** (Art. 15), monitorować `train_consistency` (2026-12-15) | [x] |
| D14 | Interpretacja „sharpening” w Wariancie D | Propozycja: MONAI `RandGaussianSharpen` (σ1 ~ U(0,5; 1), σ2 = 0,5, α z Tab. I) – zakres α z Tab. I to dokładnie jej domyślny zakres; zatarcie kamienia 0% zamiast 17% (3D). Alternatywy: klasyczna maska wyostrzająca na oryginale; usunięcie operacji (odejście od 10 operacji Art. 8) | Art. 8 Tab. I; kod MONAI; pomiar `docs/augmentacje.md` 7.4 | **MONAI `RandGaussianSharpen`** (σ1 ~ U(0,5; 1), σ2 = 0,5, α = siła koszyka) – wdrożone 2026-12-15; zatarcie kamienia na koszykach 3D: 11,7% → 0,1% | [x] |
| D15 | Sposób przełączania koszyków w D | Propozycja: wiernie Alg. 1 (następny koszyk po pogorszeniu) jako główny D; probabilistyczny wybór (bandyta / softmax po Q) tylko jako ewentualne rozszerzenie – patrz rozmowa 2026-12-15 | Art. 8 Alg. 1, Sec. V (propozycje autorów) | **Wiernie Alg. 1** (następny koszyk po pogorszeniu) – 2026-12-15. Użytkownik rozważa lepszy wybór w duchu Q-learningu (np. bandyta UCB / Thompson z nagrodą względem trendu straty) – ewentualnie jako rozszerzenie / ablacja | [x] |
| D16 | Liczba ziaren (powtórzeń treningu) | Każde ziarno = osobny trening każdego wariantu; w D ziarno wyznacza też zestaw koszyków. Propozycja: decyzja po pierwszych wynikach (minimum: 3 ziarna dla modelu 3D w porównaniu końcowym) | własna | **Na razie jeden trening na wariant = jeden zestaw koszyków** (ziarno 42) – 2026-12-15; inne ziarna / zestawy koszyków ewentualnie w ablacjach | [x] |
| D18 | Długość epoki 2.5D | Wcześniej epoka = wszystkie warstwy z kamieniem + 1,5× tyle bez (Chinese 12 690 próbek, 1586 kroków; łączony 17 053). 200 epok = 317 tys. kroków (3× więcej niż cały trening 3D, ok. 50× więcej niż Art. 2), plan 2.5D do ok. 13,5 doby. Opcje: (a) stała epoka 4000 warstw = 500 kroków jak w 3D; (b) mniej epok (np. 100–150) | Art. 2 Sec. II-E (150 epok, batch 16, ~670 warstw tylko z kamieniem na fold); Art. 11 Sec. 4.2 (segmentacja 3D nnU-Net, 100 epok; trzy warstwy tylko w module tłumaczenia obrazów); Art. 15 Sec. IV-B (2000 epok po 19 s, razem 10,6 h); własna analiza | **(a) Epoka 2.5D = 4000 warstw** (decyzja użytkownika 2026-12-17): co epokę losowane bez zwracania 1600 warstw z kamieniem + 2400 bez (proporcja 1 : 1,5 bez zmian), batch 8 → 500 kroków jak w 3D, 100 tys. kroków w 200 epokach. Ten sam budżet aktualizacji wag dla 3D i 2.5D; 200 epok i early stopping (D12) bez zmian. Czas planu 2.5D (laptop, najgorszy przypadek): 324 h → 153 h. `--slices-per-epoch 0` = dawne zachowanie. Przy okazji: architektura 2.5D różni się od Art. 2 (tam 16→128 + 256, BatchNorm, Dropout) – opisać jako własny wybór (szerokość i normalizacja jak w 3D) | [x] |
| D17 | Zbiór łączony Chinese + Barlicki | **Zdecydowane 2026-12-16:** 4 dodatkowe treningi (warianty A–D) na końcu planu. Podział = suma istniejących podziałów (314 / 67 / 68 pacjentów = 70/15/15, klasy wielkości 68–71 / 13–17 / 14–17%, brak przecieku); nowa stratyfikacja odrzucona, bo przeniosłaby pacjentów testowych modeli z jednego zbioru do treningu modelu łączonego i uniemożliwiła porównanie na tych samych pacjentach. Ewaluacja tylko na danych testowych: test łączony + osobno Chinese test i Barlicki test + `test_extra`. `tools/build_combined.py` (twarde dowiązania, `datasets/combined/` w `.gitignore`) | analiza 2026-12-16 | Suma istniejących podziałów | [x] |

---

### Proponowane ablacje (na później, decyzja 2026-12-15: na razie bez ablacji)

| # | Ablacja | Pytanie | Jak uruchomić | Źródło |
|---|---|---|---|---|
| AB1 | GIN z jądrami {1, 3} | czy adaptacja do małych obiektów (jądro 1) pomaga | `--variant C --gin-kernels 1 3` | `docs/augmentacje.md` 6.5, 6.7 |
| AB2 | C bez IPA | czy IPA daje coś ponad GIN | `--variant C --no-ipa` | Art. 15 Tab. V |
| AB3 | C bez KL | czy człon zgodności pomaga | `--variant C --consistency-weight 0` | Art. 15 Sec. IV-D-3 |
| AB4 | C bez B | efekt samego GIN/IPA wobec A | `--variant C --no-c-classic` | Art. 15 Sec. IV-A |
| AB5 | GIN bez odwracania kontrastu | czy odwrócenia pomagają w CT → CT | wymaga implementacji | analiza torbieli 41 R, `docs/augmentacje.md` 6.6 |
| AB6 | `zscore_global` zamiast `minmax` (wszystkie warianty) | wpływ normalizacji | `--norm-mode zscore_global` (najpierw P3) | Art. 15 Sec. IV-A, Art. 4 |
| AB7 | Pokrętła różnorodności GIN (α ~ U(0,5; 1), nachylenie Leaky ReLU, przesunięcie załamania) | czy więcej różnorodności GIN pomaga | wymaga drobnej implementacji | `docs/augmentacje.md` 6.6 |
| AB8 | λ (KL) = 1 lub inna normalizacja KL | czy siła członu zgodności ma znaczenie dla małych kamieni | `--consistency-weight 1` / implementacja | `docs/augmentacje.md` 6.3 |
| AB9 | D z dosłownymi zakresami Tab. I | wpływ złagodzenia zakresów | `--variant D --bucket-ranges art8` | `docs/augmentacje.md` 7.4 |
| AB10 | D z innym zestawem koszyków / innym ziarnem | zależność D od wylosowanych koszyków | `--variant D --aug-seed <n>` | D16 |
| AB11 | D z probabilistycznym wyborem koszyka (bandyta, nagroda względem trendu) | czy lepsze przełączanie pomaga | wymaga implementacji | D15, Art. 8 Sec. V |
| AB12 | ~~Kryterium `½ · (val_dice + F1 obiektowe)`~~ – wdrożone w głównym planie jako `best_dicef1.pt` (P5) | – | – | P5, Art. 4 |

Uwaga: przy jednym ziarnie różnice między ablacjami mogą być mniejsze niż szum między powtórzeniami treningu (propozycja: główne warianty z 3 ziarnami).

---

## B. Błędy w kodzie

| # | Problem | Gdzie | Źródło | Poprawka | Stan |
|---|---|---|---|---|---|
| P1 | Strata Wariantu C liczy Dice + CE tylko dla 1. widoku; Eq. 3 wymaga Lseg(T1) + Lseg(T2) + λ·KL | `src/training/trainer.py` (`_train_step`) | Art. 15 Eq. 3 | Lseg na obu widokach | [x] |
| P2 | Brak domyślnej wagi KL dla Wariantu C (λ_div = 10) | `src/training/trainer.py` (`VARIANTS`) | Art. 15 Sec. III-D | λ = 10 w `VariantSpec` C | [x] |
| P3 | `zscore_global` przy ocenie na innym zbiorze liczy statystyki z treningowej części **zbioru docelowego** (wyciek + niezgodność z treningiem) | `src/data/common.py` (`resolve_norm_stats`), `scripts/evaluate.py` | własna | Wyjaśnione 2026-12-16: przy domyślnym `minmax` (wszystkie warianty, D3) błąd nie występuje; `zscore_global` zostaje jako opcja ablacyjna (AB6) – przed jej użyciem zapisać mean/std w checkpoincie. Opis z-score: `docs/nauka_modeli.md` (Normalizacja) | [ ] |
| P4 | Bootstrap losuje nerki, a nie pacjentów (dwie nerki pacjenta są skorelowane) | `src/training/metrics.py` (`bootstrap_ci`, `aggregate_metrics`) | Art. 7 (bootstrap po pacjentach) | **Zrobione 2026-12-16**: `bootstrap_ci(..., groups=patient_id)` – każde losowanie bierze pacjentów ze zwracaniem i wszystkie ich nerki; `aggregate_metrics` robi to automatycznie (`bootstrap_unit: patient`, `n_patients` w `summary.json`); średnie bez zmian, zmienia się tylko szerokość przedziałów; testy `test_cluster_bootstrap_*` | [x] |
| P5 | `best.pt` wybierany tylko po Dice nerek z kamieniem, ignoruje FP na zdrowych nerkach (~40% ROI) | `src/training/trainer.py` (`fit`) | Art. 3 Sec. 3.4, Art. 8 (wybór po stracie walidacyjnej) | **Zmienione 2026-12-16: dwa najlepsze modele z jednego treningu** – `best_loss.pt` (najniższy `val_loss`, Art. 3) i `best_dicef1.pt` (najwyższe `val_dice_f1 = ½ · (val_dice + F1 obiektowe)`); oba do Comet, oba oceniane (+ `last.pt`). Powód: w Dice zawartym w `val_loss` duże kamienie to 98% (Chinese) / 81% (Barlicki) objętości kamieni walidacji, więc `val_loss` prawie nie widzi małych kamieni; F1 obiektowe liczy każdy kamień jednakowo. Przegląd artykułów: Art. 3 – val loss; Art. 15, 8, 2, 11 – ostatnia epoka; Art. 4 – F1 walidacji. Czy kryterium ma znaczenie – pokażą testy (porównanie `best_loss` / `best_dicef1` / `last`) | [x] |

---

## C. Braki funkcjonalne

| # | Problem | Gdzie | Źródło | Poprawka | Stan |
|---|---|---|---|---|---|
| F1 | Brak Wariantu B (klasyczne augmentacje 3D) | nowy `src/training/augmentations.py` | patrz D4–D6 | | [x] |
| F2 | Brak Wariantu C (GIN + IPA) | jw. + hook batchowy na GPU w trainerze | Art. 15 Sec. III-B, III-C, Eq. 4, Eq. 6 | | [x] |
| F3 | Brak Wariantu D (BucketAugment) | jw. + logika koszyków w trainerze | Art. 8 Alg. 1, Tab. I | | [x] |
| F4 | Walidacja nie liczy straty (potrzebne dla D i ew. P5) | `src/training/inference.py`, `trainer.py` | Art. 8 (nagroda z val loss) | Dice + CE na pełnych ROI | [x] |
| F5 | `evaluate.py` nie rozbija wyników na `weak`, tomograf, grubość warstwy | `scripts/evaluate.py`, `metrics.py` | README etapu 06 Barlicki (raport z `weak` i bez) | | [ ] |
| F6 | Augmentacje przestrzenne mogą usunąć małe kamienie (4–10 wokseli) | przyszły `augmentations.py` | własna | Maska metodą najbliższego sąsiada + kontrola utraty kamienia | [x] |
| F7 | Zakresy z Art. 8 Tab. I nie pasują do naszej skali (Art. 8: min–max pełnego HU badania; my: okno [-200, 1000]) | przyszły `augmentations.py` | Art. 8 Sec. III-D-1 | Profil `small_objects` (domyślny): szum 0,01–0,05, wygładzanie σ 0,1–1; reszta jak Tab. I; `--bucket-ranges art8` = dosłownie (ablacja). Pomiar: `docs/augmentacje.md` 7.4 | [x] |

---

## D. Niespójności i dokumentacja

| # | Problem | Gdzie | Poprawka | Stan |
|---|---|---|---|---|
| N1 | Metryki liczą kamienie 6-spójnie, eksport Barlicki 26-spójnie (Chinese: 1289 vs 1223 kamieni) | `src/training/metrics.py`, `preprocessing/export_barlicki_final.py` | Wyjaśnione 2026-12-16: dwa woksele kamienia stykające się tylko rogiem/krawędzią to jeden kamień przy spójności 26, dwa przy 6. Metryki (`metrics.py`, wykrywanie kamieni, FP, klasy wielkości) i podział Chinese (`split_chinese.py`) używają 6; eksport Barlicki, edytor masek i przeglądarki – 26. Skutek: Chinese +66 kamieni (+5,4%, 16% ROI z kamieniem), Barlicki main +19 (+4,3%, 5% ROI); klasa wielkości zmienia się w 1 ROI. W Barlickim rozbite „odłamki” mają medianę 8 wokseli (38% ≤ 3 wox) – w metrykach liczyłyby się jako osobne, łatwe do przeoczenia kamienie, mimo że eksport usuwał drobiny ≤ 3 wox liczone 26-spójnie. Propozycja: metryki na 26-spójność (podziału Chinese NIE zmieniać – wpływ na klasę wielkości: 1 ROI) | **Zrobione 2026-12-16: metryki (`src/training/metrics.py`) liczą kamienie 26-spójnie** (wykrywanie, fałszywe alarmy, klasy wielkości). Artykuły nie określają spójności. Uzasadnienie: 6-spójność rozbijała kamienie na odłamki po przekątnej (Chinese +5,4% obiektów, Barlicki +4,3%, odłamki – mediana 8 wox) liczone jako osobne, „przeoczone” kamienie; eksport Barlicki, edytor masek i przeglądarki używają 26. Podział Chinese zostaje 6-spójny (klasa wielkości różni się dla 1 ROI) – opisać w pracy | [x] |
| N2 | `requirements.txt` bez `torch` (i ew. `monai`) | `requirements.txt` | Zrobione 2026-12-16: dopisane numpy, torch (instrukcja instalacji wersji CUDA), napari + PyQt6 (edytor masek), pytest; comet_ml jako opcjonalny; nowy `requirements-totalseg.txt` dla `.venv-totalseg` | [x] |
| N3 | `docs/nauka_modeli.md` krok 2 opisuje augmentacje, których nie ma | `docs/nauka_modeli.md` | Zrobione 2026-12-16: dokument przepisany na stan bieżący (warianty A–D, strata C, batch 2/8, walidacja co 2 epoki z `val_loss`, early stopping, czasy epok, tabela ustawień z pochodzeniem, otwarte kwestie D1/P5/N1) | [x] |
| N4 | Sekcja „Struktura projektu” w README nieaktualna (`datasets/raw/` itd.) | `README.md` | Zrobione 2026-12-16: nowa struktura katalogów (articles, datasets/chinese|barlicki|iczmp, docs, figures, preprocessing, src/data|models|training, scripts, tools, tests, runs), sekcje „Instalacja” i „Trening i ewaluacja modeli”. Uwaga: `.gitignore` nadal ma martwe wpisy `datasets/raw|interim|processed` (katalogi nie istnieją; nieszkodliwe), `models/` to pusty katalog-pozostałość | [x] |
| N5 | Docstring powołuje się na „Art. 3 Table 1” jako źródło układu sieci; Table 1 to wyniki, układ (24–320, InstanceNorm, LeakyReLU) jest własny | `src/models/resunet3d.py` | Poprawić cytowanie | [ ] |
| N6 | Okno [-200, 1000] w Art. 4 dotyczy klasyfikatora FP, nie segmentacji; Art. 3 używa [-135, 215] | `src/data/preprocessing.py` (docstring) | Doprecyzować cytowanie | [ ] |
| N7 | Hiperparametry nie z artykułów: weight decay 1e-2, cosine LR, wagi Gaussa w sliding window, Dice tylko dla kamienia liczony na batchu | `trainer.py`, `inference.py`, `losses.py` | Oznaczyć w pracy jako własne wybory (albo zmienić na wartości z artykułów) | [ ] |

---

## E. Uwagi do opisania w pracy (bez zmian w kodzie)

- Główna różnica Chinese ↔ Barlicki to rozmiar kamieni i grubość warstw, nie jasność tkanek: HU miąższu 26,3 vs 27,7; maks. HU kamienia 1380 vs 707; 2,5 mm: 46% vs 87% badań. GIN tego nie symuluje (zmienia tylko intensywność/teksturę).
- Niezrównoważenie klas w Barlickim 4× silniejsze (0,153% vs 0,038% wokseli); mediana 137 vs 1548 wokseli kamienia na nerkę z kamieniem.
- Różny sposób rysowania masek (Chinese: 3D Slicer + radiolodzy, Art. 3 Sec. 3.1.3; Barlicki: próg ≥ 130 HU na siatce po resamplingu) obniża Dice niezależnie od modelu.
- Wariant C: ok. 2× dłuższy trening i 2,5× więcej pamięci (Art. 15 Sec. V); możliwy lekki spadek na domenie źródłowej (Art. 15 Sec. IV-E).

---

## Dziennik zmian

| Data | Punkt | Co zrobiono |
|---|---|---|
| 2026-12-17 | D18 | Epoka 2.5D = 4000 warstw (`slices_per_epoch`, `--slices-per-epoch`; `KidneyStone25DTrainDataset.resample_epoch` losuje też warstwy z kamieniem), test `test_25d_slices_per_epoch_caps_epoch_and_keeps_ratio` (64 testy), czasy 2.5D w `run_plan.py` (pomiar: trening 2,2 min / epoka zamiast 6,3), opisy w `nauka_modeli.md`, poprawione odwołania do Art. 2 i Art. 11 w `unet3plus_25d.py`. Plan 2.5D jako drugi, równoległy plan: `run_plan.py --models unet3plus25d` → `runs/plan25d`, tag `plan25d`; `run_linux.sh --plan 25d` (osobny log, blokada, autostart) |
| 2026-12-15 | — | Utworzenie listy na podstawie analizy |
| 2026-12-15 | F1–F4, F6, P1, P2, D6 | Warianty B, C, D w `src/training/augmentations.py`; strata C wg Art. 15 Eq. 3 (Lseg na obu widokach, KL × 10); `val_loss` na pełnych ROI; ochrona małych kamieni. Opis: `docs/augmentacje.md`. D2–D5, D7, D8 przyjęte tymczasowo |
| 2026-12-15 | D10 | Jądra GIN = 1 (`--gin-kernels`, domyślnie 1); naprawiona degeneracja GIN na danych ≥ 0 (standaryzacja próbki, Art. 15 Sec. IV-A); pomiar `scripts/measure_gin_contrast.py`; stary rysunek zachowany jako `figures/aug_variant_C_stara_wersja_art15_jadra_1_3.png` |
| 2026-12-15 | D10 | Analiza rodziny przekształceń GIN (jądro 1) i test torbieli (41 R): odwrócenia kontrastu zostają, jądro 1 bez zmian do wyników; pokrętła zapisane w `docs/augmentacje.md` 6.6 |
| 2026-12-15 | D1–D3, D7, D11–D13 | Decyzje: C = B + GIN/IPA; minmax (zscore jako ablacja); D7 zatwierdzone z opisem zagrożeń; te same epoki + early stopping (wstępnie); D11 i D13 – propozycje; lista ablacji AB1–AB8 |
| 2026-12-15 | D11–D13 | Batch 8 w 2.5D dla wszystkich wariantów; `val_every` 2, early stopping 15 rund (30 epok); λ = 10 |
| 2026-12-16 | D1 | Pierwsza seria: tylko 3D, 8 treningów (Chinese, potem Barlicki), ewaluacja `best` i `last` na teście własnym, drugiego zbioru i `test_extra` (`docs/plan_nauki.md`, `scripts/run_plan.py`); Comet: metryki, ewaluacje, modele `best` (nadpisywany) i `last` z weryfikacją przez API (`src/training/comet_logger.py`, `scripts/comet_upload.py`); checkpointy w `<bieg>/checkpoints/`, wyniki w `<bieg>/eval/`; `requirements-train.txt` (+ `comet_ml`); `evaluate.py`: nazwa zbioru w katalogu, `--split all`, `--comet`. Instalacja pod Linuksa – w następnym kroku |
| 2026-12-16 | D17 | Zbiór łączony (`tools/build_combined.py`), biegi 9–12 planu (`combined_resunet3d_var{A..D}`), 12 ewaluacji na bieg; razem 12 treningów, ok. 93 h |
| 2026-12-16 | metryki | Decyzja: metryk klinicznych z artykułów (czułość na poziomie nerki / pacjenta, FP na pacjenta – Art. 4, zgodność objętości – Art. 4, 10, 12) nie dodajemy do ewaluacji – policzymy je po treningu z `per_roi_metrics.csv` |
| 2026-12-16 | P5, D12 | Dwa najlepsze modele (`best_loss.pt`, `best_dicef1.pt`) + `last.pt`, 9 ewaluacji na bieg, F1 obiektowe w metrykach; early stopping: 50 walidacji bez poprawy obu kryteriów; `INSTRUKCJA_DANYCH.txt` |
| 2026-12-16 | P5 | `best.pt` / early stopping po `val_loss` (opcja A, Art. 3); opcja C zapisana jako AB12 |
| 2026-12-16 | P3, P4 | P4: bootstrap po pacjentach (Art. 7); P3: wyjaśnione – nie dotyczy `minmax`, opis z-score w `nauka_modeli.md` |
| 2026-12-16 | N1 | Metryki obiektowe na 26-spójność; test `test_26_connectivity` |
| 2026-12-16 | N3 | `docs/nauka_modeli.md` przepisany na stan bieżący; poprawiony komentarz batcha w `trainer.py` |
| 2026-12-16 | N1–N4 | N2: requirements.txt + requirements-totalseg.txt; N4: README (struktura, instalacja, trening); N1 i N3 wyjaśnione, czekają na decyzję |
| 2026-12-15 | D14–D16 | Sharpening = `RandGaussianSharpen`; przełączanie wg Alg. 1; jeden zestaw koszyków. Wariant D domyślnie: zatarcie kamienia 0,1% (3D) / 0,6% (2.5D) |
| 2026-12-15 | F7, D14–D16 | Profil zakresów D `small_objects` (szum, wygładzanie złagodzone) jako domyślny; otwarte: interpretacja sharpeningu, przełączanie koszyków, liczba ziaren |
| 2026-12-15 | F7 | Zakresy Art. 8 Tab. I wzięte dosłownie + `--bucket-intensity-scale`; szum 0,3 zakrywa kamień – do decyzji |
