# Jak przebiega nauka modeli: 3D Res U-Net i 2.5D U-Net3+

Dokument opisuje krok po kroku, co dzieje się podczas treningu obu modeli segmentacji kamieni
nerkowych – **stan kodu z 2026-12-16** (`src/training/`, `scripts/train.py`). Szczegóły augmentacji:
[augmentacje.md](augmentacje.md); otwarte decyzje: [problemy_trening.md](problemy_trening.md).

---

## 0. Idea nauki

Sieć to funkcja z milionami parametrów (wag), na początku losowych. Nauka to wielokrotne
powtarzanie trzech czynności:

1. pokaż sieci przykład,
2. zmierz, jak bardzo się pomyliła (funkcja straty),
3. lekko popraw wagi, żeby następnym razem pomyliła się mniej.

Po dziesiątkach tysięcy poprawek wagi układają się tak, że sieć rozpoznaje kamienie.

### Dane

Trening domyślnie na zbiorze Guangzhou (`datasets/chinese/preprocessed_roi_sdt/manifest.json`;
inny zbiór: `--manifest`). Jednostką jest **ROI jednej nerki** (0,75 × 0,75 × 1,25 mm).

| Split | ROI (nerki) | w tym z kamieniem | Rola |
|---|---|---|---|
| `train` | 346 | 205 | sieć zmienia na nich wagi |
| `val` | 74 | 46 | wybór najlepszej epoki, early stopping, nagroda BucketAugment (Wariant D) |
| `test` | 75 | 46 | ocena końcowa, **uruchamiana raz** |

- Podział jest rozłączny na poziomie pacjenta: obie nerki pacjenta są zawsze w tym samym splicie.
  Sprawdza to `load_manifest()`.
- Plan eksperymentu (D1): trening na Barlickim **albo** na Chinese (`--manifest`), test w tej samej
  domenie i dodatkowe sprawdzenie na teście drugiego zbioru – [plan_nauki.md](plan_nauki.md).
- Augmentacja działa wyłącznie na batchu treningowym. Walidacja i test widzą zwykłe obrazy.
- Normalizacja: okno HU [−200, 1000], potem `minmax` do [0, 1] (`src/data/preprocessing.py`) –
  szczegóły niżej.
- Maska: `1` = kamień, `0` = tło i nerka.

### Normalizacja jasności: `minmax` (używana) i `zscore_global` (opcja)

Sieć dostaje liczby, a nie HU. Najpierw obcinamy wartości do okna [−200, 1000] HU (wszystko poniżej
−200 staje się −200, powyżej 1000 – 1000), potem zamieniamy je na małe liczby:

| | `minmax` – **domyślna, wszystkie warianty (decyzja D3)** | `zscore_global` – opcja do ablacji AB6 |
|---|---|---|
| Wzór | `(HU + 200) / 1200` → zakres [0, 1] | `(HU − średnia) / odchylenie` → średnia 0, odchylenie 1 |
| Przykład | −200 HU → 0; 0 HU → 0,17; 30 HU (miąższ) → 0,19; 1000 HU → 1 | Chinese train: średnia 3,6 HU, odchylenie 108,8 HU → −200 HU → −1,87; 30 HU → 0,24; 1000 HU → 9,16 |
| Skąd parametry | stałe (okno) – nie zależą od danych | średnia i odchylenie **policzone raz z części treningowej** (cache w `norm_stats_zscore_global_train.json`) |
| Źródło | Art. 3, Art. 8 | Art. 4, Art. 15 |

Z-score (standaryzacja) przesuwa i skaluje dane tak, żeby miały średnią 0 i odchylenie 1 – typowa
normalizacja w uczeniu maszynowym. Z perspektywy sieci obie wersje to ta sama informacja w innej
skali (pierwsza warstwa i InstanceNorm i tak dostosowują się do skali), dlatego wybrano prostszy
i niezależny od danych `minmax`. GIN w Wariancie C standaryzuje każdy patch osobno, niezależnie od tej
opcji.

**Uwaga (P3):** przy `zscore_global` ewaluacja na innym zbiorze (`evaluate.py --manifest ...`) liczy dziś
średnią i odchylenie z części treningowej **zbioru ocenianego**, a nie z treningu modelu – to
niespójność i wyciek informacji z domeny docelowej. Przy `minmax` problem nie występuje. Przed
ablacją AB6 trzeba zapisywać statystyki w checkpoincie.

---

## 1. Jeden krok nauki (iteracja), wspólny dla obu modeli

1. **Batch:** DataLoader podaje paczkę przykładów (3D: 2 patche, 2.5D: 8 slabów – tak samo we
   wszystkich wariantach, decyzja D11).
2. **Augmentacja na GPU** (`src/training/augmentations.py`), zależnie od wariantu:

   | Wariant | Co się dzieje z batchem |
   |---|---|
   | **A** | nic |
   | **B** | klasyczne: odbicie L–P, obrót ±10° + skala, deformacja elastyczna, jasność, kontrast, gamma, szum, rozmycie |
   | **C** | B, potem GIN + IPA → **dwa widoki** T1 i T2 każdego obrazu (sieć dostaje 2× więcej obrazów) |
   | **D** | bieżący koszyk BucketAugment (5 operacji, zawsze wszystkie) |

3. **Forward:** dla każdego woksela sieć zwraca dwie liczby (tło, kamień), które softmax zamienia na
   prawdopodobieństwa, np. 0,93 / 0,07.
4. **Funkcja straty** – **Dice + Cross-Entropy**, wagi 1 : 1 (Art. 8, Art. 11, Art. 15):
   - Cross-Entropy ocenia każdy woksel osobno i uczy precyzyjnych krawędzi;
   - Dice ocenia nakładanie się całej plamy na prawdziwą i nie daje się oszukać tłem (kamień to
     ok. 0,05% wokseli ROI). Liczony tylko dla klasy „kamień”, łącznie dla całego batcha (*batch Dice*);
   - **Wariant C:** `Lseg(T1) + Lseg(T2) + 10 · KL(T1 ‖ T2)` (Art. 15 Eq. 3) – oba widoki mają trafić
     w maskę i dać zgodne predykcje.
5. **Backward:** gradient, czyli dla każdej wagi kierunek, w którym zmniejsza się błąd. Obliczenia w
   mieszanej precyzji (AMP) ze skalowaniem gradientu.
6. **Krok optymalizatora:** **AdamW**, lr 1e-4 (Art. 8), weight decay 1e-2.

---

## 2. Model 3D Res U-Net

### Przykład treningowy

- Kostka `96 × 96 × 96` (Art. 8), tensor `(1, 96, 96, 96)`, maska `(96, 96, 96)`.
- Źródło: `KidneyStone3DTrainDataset`.
- Sposób losowania:
  - z prawdopodobieństwem `fg_prob = 0.65`: nerka z kamieniem, patch wokół losowego woksela kamienia
    przesunięty o ±32 woksele (*jitter*), przy czym kamień zawsze zostaje w patchu;
  - w pozostałych przypadkach: dowolna nerka (również zdrowa) i losowy patch;
  - ROI mniejsze niż 96 (minimalne Z = 77) są dopełniane symetrycznie wartością −1024 HU, czyli 0
    po normalizacji.
- Obserwacja: losowe patche zawierają kamień w ok. 54% przypadków, bo ROI są ciasne. Łącznie ok. 84%
  patchy ma kamień.

### Epoka

Patche są losowane, więc epoka to umowna liczba losowań: `samples_per_epoch = 1000`.

**Część treningowa** (batch 2 → **500 kroków**):

1. `model.train()`.
2. 500 razy: wylosuj 2 patche `(2, 1, 96, 96, 96)` → augmentacja wariantu → forward → strata →
   backward → krok AdamW. W Wariancie C do sieci trafiają 4 obrazy (T1 i T2 obu patchy).
3. Zapisz średnią stratę treningową (`train_loss`, `train_ce`, `train_dice_loss`, `train_consistency`).

**Część walidacyjna – co 2 epoki** (`model.eval()`, bez gradientu, bez augmentacji):

1. Dla każdego z 74 ROI z `KidneyStone3DEvalDataset`:
   - **sliding window:** okno 96³ przesuwane po całym wolumenie z zakładką 50%; w miejscach zakładek
     wyniki są uśredniane z wagami Gaussa (środek okna ważniejszy niż brzegi);
   - próg 0,5 daje binarną predykcję; `pad_info.crop(...)` usuwa dopełnienie;
   - metryki ROI: Dice, IoU, precyzja, czułość, wykrycia kamieni, fałszywe alarmy oraz składniki
     straty walidacyjnej. Kamienie (obiekty) liczone są **26-spójnie** – woksele stykające się ścianą,
     krawędzią albo rogiem to jeden kamień (decyzja N1).
2. **`val_loss`** = Dice + CE liczone na pełnych ROI całego `val`, także na zdrowych nerkach (tak jak
   strata treningowa). **Jeśli najniższy dotąd → `best_loss.pt`** (Art. 3: *„the best models were
   selected based on validation loss”*). Równolegle **`val_dice_f1` = ½ · (val_dice + F1 obiektowe)** –
   jeśli najwyższy dotąd → `best_dicef1.pt` (decyzja P5: dwa najlepsze modele z jednego treningu). Ta sama liczba steruje early stoppingiem i jest nagrodą
   Wariantu D. Logowane są też: `val_dice` (średni Dice po ROI z kamieniem – Dice zdrowej nerki jest
   nieokreślony), Dice globalny, czułość, precyzja, czułość obiektowa, fałszywe alarmy na ROI,
   swoistość dla zdrowych nerek.
3. **Wariant D:** po walidacji aktualizacja koszyka (pogorszenie `val_loss` → następny koszyk).
4. Scheduler: **cosine** od 1e-4 do 1e-6 w ciągu 200 epok (krok po każdej epoce).

### Szkic pętli

```python
for epoch in range(200):
    model.train()
    for batch in train_loader:                          # 1000 patchy / batch 2 = 500 kroków
        x, y = batch["image"].cuda(), batch["mask"].cuda()
        x, y = augmenter(x, y)                          # A: brak; C: zwraca (T1, T2)
        with autocast():
            loss = dice_ce(model(x), y)                 # C: Lseg(T1) + Lseg(T2) + 10 * KL
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
    scheduler.step()

    if (epoch + 1) % 2 == 0:                            # walidacja co 2 epoki
        rows = evaluate_model(model, val_ds, ...)       # sliding window, metryki na pełnych ROI
        val_dice, val_loss = ...
        augmenter.update(val_loss)                      # tylko Wariant D
        if val_loss < best_loss: save("best_loss.pt")              # P5
        if val_dice_f1 > best_dicef1: save("best_dicef1.pt")       # P5
        if 50 walidacji bez poprawy obu kryteriów: break            # early stopping (100 epok)
    save("last.pt")
```

---

## 3. Model 2.5D U-Net3+

### Przykład treningowy

- Trzy kolejne warstwy osiowe `[z-1, z, z+1]` jako 3 kanały: tensor `(3, 192, 192)`.
- Etykieta: maska **tylko środkowej** warstwy `z`, kształt `(192, 192)`.
- Ciągłość w osi Z: Art. 11. Rozmiar 192 × 192: Art. 15.
- Na brzegach wolumenu powtarzamy warstwę brzegową: `[0, 0, 1]`.
- Źródło: `KidneyStone25DTrainDataset`.
- Indeks warstw w `train`: **5 076** z kamieniem (`positive_slices`) i **34 870** bez (`negative_slices`).
- XY mniejsze niż 192 jest dopełniane. Większe (32 z 495 ROI) jest przycinane wokół kamienia
  z przesunięciem ±24 px, a dla warstw bez kamienia losowo.

### Epoka

**Część treningowa** (decyzja D18, 2026-12-17: epoka ma stałą długość **4000 warstw**):

1. **`train_ds.resample_epoch(seed + epoch)`** losuje bez zwracania **1600 warstw z kamieniem**
   (z 5 076) i **2400 warstw bez kamienia** (z 34 870), razem **4000** przykładów. Proporcja 1 : 1,5
   (`neg_to_pos_ratio`) zostaje taka jak wcześniej.
2. `shuffle=True` miesza pacjentów oraz warstwy z kamieniem i bez.
3. Batch 8 → **500 kroków**, tyle samo co w modelu 3D (1000 patchy / batch 2): augmentacja wariantu →
   forward → strata (maska środkowej warstwy) → backward → krok. W Wariancie C sieć dostaje 16 obrazów
   (T1 i T2 każdego slabu); GIN i mapa IPA są wspólne dla trzech warstw slabu.
4. Obie pule rotują się między epokami. Warstw z kamieniem losowane jest 31,5% na epokę, więc po
   5 epokach sieć zobaczy ok. 85% z nich, po 10 epokach ok. 98%. Przez 200 epok każda warstwa
   z kamieniem trafia do treningu średnio **ok. 63 razy**. Warstw bez kamienia losowane jest 6,9% na
   epokę: po 20 epokach ok. 76%, po 50 ok. 97%.
5. Zbiory: Chinese 5 076 / 34 870 warstw (z / bez kamienia), Barlicki 1 745 / 28 630, łączony
   6 821 / 63 500. Epoka zawsze ma 4000 warstw (Barlicki wcześniej i tak miał 4 363, więc prawie
   bez zmian). `--slices-per-epoch 0` przywraca dawne zachowanie (wszystkie warstwy z kamieniem
   + 1,5 × tyle bez kamienia).

**Dlaczego 4000 (D18).** Wcześniej epoka zawierała wszystkie warstwy z kamieniem: Chinese 12 690
przykładów (1586 kroków), łączony 17 053 (2132 kroki). 200 takich epok to 317 tys. kroków na Chinese,
**3 razy więcej niż cały trening 3D** (100 tys.) i ok. 50 razy więcej niż w Art. 2 (U-Net3+ na
kamieniach: ok. 670 warstw na fold, batch 16, 150 epok, czyli ok. 6 tys. kroków). Plan 2.5D trwałby
w najgorszym razie ok. 13,5 doby. Przy 4000 warstwach oba modele mają **ten sam budżet: 500 kroków
na epokę i 100 tys. kroków w całym treningu**, więc porównanie 3D z 2.5D nie faworyzuje żadnego
z nich liczbą aktualizacji wag. Liczba epok (200) i early stopping (D12) się nie zmieniają.

**Część walidacyjna – co 2 epoki** (dla każdego z 74 ROI):

1. `KidneyStone25DEvalDataset` zwraca cały wolumen `(Z, Y', X')`. XY jest dopełnione do wielokrotności
   16 (min. 192), bo U-Net czterokrotnie zmniejsza obraz o połowę (2⁴ = 16).
2. `volume_to_slabs(image)` daje `(Z, 3, Y', X')`, czyli jeden wycinek na warstwę.
3. Predykcja wszystkich warstw w paczkach i złożenie z powrotem w wolumen 3D (Art. 11).
4. `pad_info.crop(...)`, potem **te same metryki 3D na całym ROI** co w modelu 3D, najlepsze modele,
   aktualizacja koszyka (D), scheduler, early stopping – jak w punkcie 2.

### Szkic pętli

```python
for epoch in range(200):
    train_ds.resample_epoch(seed + epoch)               # obowiązkowo przed każdą epoką (1600 + 2400 warstw)
    model.train()
    for batch in train_loader:                          # 4000 slabów / batch 8 = 500 kroków
        x, y = augmenter(batch["image"].cuda(), batch["mask"].cuda())
        ...                                             # jak w 3D
    scheduler.step()

    if (epoch + 1) % 2 == 0:
        for sample in val_ds:
            slabs = volume_to_slabs(sample["image"])    # (Z, 3, Y', X')
            prob = cat([softmax(model(c))[:, 1] for c in slabs.split(16)])   # (Z, Y', X')
            ...                                         # metryki 3D na orig_shape, jak w 3D
```

---

## 4. Porównanie modeli

| | 3D Res U-Net | 2.5D U-Net3+ |
|---|---|---|
| Wejście | `(1, 96, 96, 96)` | `(3, 192, 192)` |
| Etykieta | `(96, 96, 96)` | `(192, 192)`, środkowa warstwa |
| Batch (wszystkie warianty) | 2 | 8 |
| Epoka | 1000 losowych patchy | 4000 warstw (1600 z kamieniem + 2400 bez), losowane co epokę |
| Kroki / epoka | 500 | 500 |
| Kroki w 200 epokach | 100 tys. | 100 tys. |
| Przed epoką | nic | `resample_epoch` |
| Walidacja | sliding window 3D | warstwa po warstwie, złożenie w 3D |
| Miara | metryki 3D na całym ROI – identyczne dla obu, co pozwala uczciwie porównać modele | |

### Czas (RTX 5070 Laptop, 8 GB, AMP; pomiary 2026-12-15, 2.5D po D18: 2026-12-17)

| | 3D, trening / epoka | 2.5D, trening / epoka |
|---|---:|---:|
| A, B, D | ok. 1,6 min | ok. 2,2 min (przed D18: 6,3 min) |
| C (2 widoki) | ok. 3,1 min | ok. 4,3 min – szacunek 2× A (przed D18: 13 min) |
| walidacja Chinese, 74 ROI (co 2 epoki) | ok. 0,6 min | ok. 2 min |

Pełne 200 epok na Chinese to w 3D ok. 6 h (A/B/D) i 11 h (C), w 2.5D ok. 11 h (A/B/D) i 18 h (C)
(przed D18: 24 h i 46 h). W 2.5D walidacja to już ok. 1/3 czasu, bo liczy całe wolumeny warstwa po
warstwie. Cały plan 2.5D (12 biegów): najgorszy przypadek ok. 153 h (6,4 doby) zamiast ok. 324 h;
early stopping zwykle to skraca, szybsza karta też.

---

## 5. Przebieg wielu epok

- **Limit 200 epok, ten sam dla wszystkich wariantów** (decyzja D12). Dla porównania w artykułach:
  100 (Art. 11), 150 (Art. 2), 200 (Art. 3), 500 (Art. 8), 1000 (Art. 10), 2000 (Art. 15).
- **Early stopping:** walidacja co 2 epoki; trening kończy się dopiero po **50 walidacjach (100 epokach) bez
  poprawy obu kryteriów** – tylko jako bezpiecznik (D12). Poprzednio: 15 walidacji (30 epok)
  poprawy** `val_loss` (spadku). Artykuły nie podają cierpliwości dla segmentacji (Art. 7: 5 epok przy limicie
  25, klasyfikacja).
- Scheduler cosine jest rozpisany na pełne 200 epok – przy wcześniejszym zatrzymaniu learning rate nie
  zdąży spaść do minimum.
- Śledzimy krzywe w `runs/<bieg>/history.csv`:
  - **strata treningowa:** zwykle spada przez cały czas;
  - **`val_dice` i `val_loss`:** rosną / spadają, potem się wypłaszczają. Spadek `val_dice` przy dalej
    malejącej stracie treningowej oznacza **przeuczenie**;
  - Wariant C: `train_consistency` (człon KL); Wariant D: `aug_bucket`, `aug_reward`
    (+ `bucket_augment.json`).
- Zapisujemy **dwa najlepsze modele** (`best_loss.pt`, `best_dicef1.pt`) i ostatni (`last.pt`, służy też
  do wznawiania: `--resume runs/<bieg>/checkpoints/last.pt`); wszystkie trzy trafiają do Comet i są
  oceniane na testach.
- `test` uruchamiamy raz, na końcu, dla ostatecznie wybranych modeli:
  `python scripts\evaluate.py --checkpoint runs\<bieg>\checkpoints\best_loss.pt --split test` (metryki z 95% przedziałami
  bootstrap – losowani są **pacjenci**, obie nerki pacjenta razem; podział na małe / średnie / duże
  kamienie).

---

## 6. Ustawienia treningu i ich pochodzenie

| Ustawienie | Wartość | Źródło |
|---|---|---|
| Strata | Dice (tylko kamień, batch Dice, smooth 1e-5) + CE, 1 : 1 | Dice + CE: Art. 8, 11, 15; szczegóły Dice – własne |
| Strata Wariantu C | `Lseg(T1) + Lseg(T2) + 10·KL` | Art. 15 Eq. 3, Sec. III-D |
| Optymalizator | AdamW, lr 1e-4 | Art. 8 |
| Weight decay | 1e-2 | własne (domyślne PyTorch) |
| Scheduler | cosine 1e-4 → 1e-6 | własne (Art. 8: MultiStep, Art. 3: ReduceLROnPlateau – dostępne opcją `--scheduler`) |
| Batch | 3D: 2, 2.5D: 8 – wszystkie warianty | 3D: Art. 8; 2.5D: własne (D11; Art. 2 ma 16) |
| Epoki / early stopping | 200 / 50 walidacji (100 epok) bez poprawy obu kryteriów | własne (D12) |
| Długość epoki | 3D: 1000 patchy; 2.5D: 4000 warstw (1600 z kamieniem + 2400 bez) – w obu 500 kroków | własne (D18); Art. 2: ok. 670 warstw (tylko z kamieniem) na epokę, 150 epok |
| Architektura 2.5D | U-Net3+ 32→512 filtrów, InstanceNorm, bez Dropout, softmax 2 klasy | U-Net3+: Art. 2 [Huang 2020]; szerokość i normalizacja – własne, jak w 3D (Art. 2 używa lżejszej wersji 16→128 + 256, BatchNorm, Dropout) |
| Patch / wejście | 96³ / 3 × 192 × 192 | Art. 8 / Art. 11 + Art. 15 |
| `fg_prob`, `neg_to_pos_ratio`, jitter | 0,65 / 1,5 / ±32 i ±24 | własne |
| Sliding window | okno 96³, zakładka 50%, wagi Gaussa | własne (Art. 8: okno 128³) |
| Próg predykcji | 0,5 | – |
| Mieszana precyzja (AMP), ziarno | tak, 42 | – |
| Najlepsze modele | `best_loss.pt` (najniższy `val_loss`) i `best_dicef1.pt` (najwyższe `½ · (val_dice + F1 obiektowe)`) | `val_loss`: Art. 3; `val_dice_f1`: własne, F1 jak w Art. 4 (decyzja P5) |

---

## 7. Otwarte kwestie wpływające na trening


---

## Uwaga do cytowań

Wartości `fg_prob = 0.65`, `neg_to_pos_ratio = 1.5` i jitter ±32/±24 to własne hiperparametry.
Nie pochodzą z żadnego z artykułów Art. 8–15. W Art. 15 (Sec. IV-A) trzy kanały wejścia powstają
przez powielenie jednej warstwy, a idea sąsiednich warstw pochodzi z Art. 11.
