# Jak przebiega nauka modeli: 3D Res U-Net i 2.5D U-Net3+

Dokument opisuje krok po kroku, co dzieje się podczas treningu obu modeli segmentacji kamieni
nerkowych na oczyszczonym zbiorze Guangzhou (`datasets/chinese/preprocessed_roi_sdt/manifest.json`).
Liczby pochodzą z zaimplementowanych datasetów (`src/data/`).

Elementy oznaczone **[do ustalenia]** nie są jeszcze zaimplementowane. Podane wartości to propozycje
oparte na artykułach.

---

## 0. Idea nauki

Sieć to funkcja z milionami parametrów (wag), na początku losowych. Nauka to wielokrotne
powtarzanie trzech czynności:

1. pokaż sieci przykład,
2. zmierz, jak bardzo się pomyliła (funkcja straty),
3. lekko popraw wagi, żeby następnym razem pomyliła się mniej.

Po dziesiątkach tysięcy poprawek wagi układają się tak, że sieć rozpoznaje kamienie.

### Dane

| Split | ROI (nerki) | w tym z kamieniem | Rola |
|---|---|---|---|
| `train` | 346 | 205 | sieć zmienia na nich wagi |
| `val` | 74 | 46 | wybór najlepszej epoki i hiperparametrów |
| `test` | 75 | 46 | ocena końcowa, **uruchamiana raz** |

- Podział jest rozłączny na poziomie pacjenta: obie nerki pacjenta są zawsze w tym samym splicie
  (Art. 9 Sec. 4.3, Art. 13 *Data preparation*). Sprawdza to `load_manifest()`.
- Augmentacja działa wyłącznie na `train`. Datasety ewaluacyjne nie mają losowości.
- Normalizacja: okno HU [-200, 1000], potem `minmax` do [0, 1] (szczegóły w `src/data/preprocessing.py`).
- Maska: `1` = kamień, `0` = tło i nerka.

---

## 1. Jeden krok nauki (iteracja), wspólny dla obu modeli

1. **Batch:** DataLoader podaje paczkę przykładów.
2. **Augmentacja** (tylko `train`, Warianty B/C/D, na GPU): obroty, zmiany kontrastu, szum, GIN/IPA,
   koszyki BucketAugment. Ten sam kamień za każdym razem wygląda trochę inaczej, więc sieć nie uczy
   się na pamięć. Wariant A – bez augmentacji. Szczegóły: `docs/augmentacje.md`.
3. **Forward:** dla każdego woksela sieć zwraca dwie liczby (tło, kamień), które softmax zamienia na
   prawdopodobieństwa, np. 0,93 / 0,07.
4. **Funkcja straty** mierzy błąd jedną liczbą. Proponowana: **Dice + Cross-Entropy**
   (Art. 8 Sec. III-D-1, Art. 11 Sec. 4.2, Art. 15 Sec. III-D). **[do ustalenia]**
   - Cross-Entropy ocenia każdy woksel osobno i uczy precyzyjnych krawędzi.
   - Dice loss ocenia nakładanie się całej plamy na prawdziwą i nie daje się oszukać tłem
     (kamień to ok. 0,05% wokseli ROI).
5. **Backward:** gradient, czyli dla każdej wagi kierunek, w którym zmniejsza się błąd.
6. **Krok optymalizatora:** każda waga przesuwa się o krok wielkości *learning rate*.
   Przykłady z artykułów: AdamW, lr 1e-4 (Art. 8); Adam, lr 3e-4 (Art. 15); SGD, lr 1e-2 (Art. 11).
   **[do ustalenia]**

---

## 2. Model 3D Res U-Net

### Przykład treningowy

- Kostka `96 × 96 × 96` (Art. 8 Sec. III-D-1), tensor `(1, 96, 96, 96)`, i maska `(96, 96, 96)`.
- Źródło: `KidneyStone3DTrainDataset`.
- Sposób losowania:
  - z prawdopodobieństwem `fg_prob = 0.65`: nerka z kamieniem, patch wokół losowego woksela kamienia
    przesunięty o ±32 woksele (*jitter*), przy czym kamień zawsze zostaje w patchu;
  - w pozostałych przypadkach: dowolna nerka (również zdrowa) i losowy patch;
  - ROI mniejsze niż 96 (minimalne Z = 77) są dopełniane symetrycznie wartością -1024 HU, czyli 0 po normalizacji.
- Obserwacja: losowe patche zawierają kamień w ok. 54% przypadków, bo ROI są ciasne. Łącznie ok. 84%
  patchy ma kamień. Wartość `fg_prob` można później obniżyć.

### Epoka

Patche są losowane, więc epoka to umowna liczba losowań: `samples_per_epoch = 1000`.

**Część treningowa** (przy batchu 2 to ok. 500 kroków):

1. `model.train()`.
2. 500 razy: wylosuj 2 patche `(2, 1, 96, 96, 96)`, augmentacja, forward, loss, backward, krok optymalizatora.
3. Zapisz średnią stratę treningową.

**Część walidacyjna** (`model.eval()`, `torch.no_grad()`, wagi się nie zmieniają):

1. Dla każdego z 74 ROI z `KidneyStone3DEvalDataset`:
   - **sliding window:** okno 96³ przesuwane po całym wolumenie z zakładką (np. 50%), w miejscach
     zakładek wyniki się uśrednia (Art. 8: okno 128³);
   - próg 0,5 daje binarną predykcję;
   - `pad_info.crop(pred)` usuwa padding, wynik ma kształt `orig_shape`;
   - Dice dla tego ROI.
2. Średni Dice z `val` to wynik epoki. Jeśli jest najlepszy dotąd, zapisujemy `best.pt`.
3. Scheduler learning rate, np. spadek ×0,1 w połowie treningu (Art. 8). **[do ustalenia]**

### Szkic pętli

```python
for epoch in range(num_epochs):
    model.train()
    for batch in train_loader:                 # 1000 patchy / batch_size
        logits = model(batch["image"].cuda())  # (B, 2, 96, 96, 96)
        loss = dice_ce(logits, batch["mask"].cuda())
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    scheduler.step()

    model.eval()
    with torch.no_grad():
        for sample in val_loader:              # batch_size=1, collate_eval
            prob = sliding_window(model, sample["image"], roi=(96, 96, 96), overlap=0.5)
            pred = sample["pad_info"][0].crop(prob.argmax(1))
            ...                                # Dice na orig_shape
```

---

## 3. Model 2.5D U-Net3+

### Przykład treningowy

- Trzy kolejne warstwy osiowe `[z-1, z, z+1]` jako 3 kanały: tensor `(3, 192, 192)`.
- Etykieta: maska **tylko środkowej** warstwy `z`, kształt `(192, 192)`.
- Ciągłość w osi Z: Art. 11 Sec. 3.1 / Fig. 3. Rozmiar 192×192: Art. 15 Sec. IV-A.
- Na brzegach wolumenu powtarzamy warstwę brzegową: `[0, 0, 1]`.
- Źródło: `KidneyStone25DTrainDataset`.
- Indeks warstw w `train`: **5 076** z kamieniem (`positive_slices`) i **34 870** bez (`negative_slices`).
- XY mniejsze niż 192 jest dopełniane. Większe (32 z 495 ROI) jest przycinane wokół kamienia
  z przesunięciem ±24 px, a dla warstw bez kamienia losowo.

### Epoka

**Część treningowa:**

1. **`train_ds.resample_epoch(seed=epoch)`**: wszystkie 5 076 warstw z kamieniem
   i 1,5 × 5 076 = 7 614 nowo wylosowanych warstw bez kamienia, razem **12 690** przykładów.
2. `shuffle=True` miesza pacjentów oraz warstwy z kamieniem i bez.
3. Przy batchu 8 (domyślny dla wszystkich wariantów, decyzja D11) to ok. **1586 kroków**: forward (maska środkowej warstwy), loss, backward, krok.
4. Warstwy bez kamienia rotują się między epokami. W jednej epoce losowane jest 21,8% z nich, więc po
   5 epokach sieć zobaczy ok. 71%, po 10 epokach ok. 91%, a po 20 epokach ok. 99% wszystkich warstw bez kamienia.

**Część walidacyjna** (dla każdego z 74 ROI):

1. `KidneyStone25DEvalDataset` zwraca cały wolumen `(Z, Y', X')`. XY jest dopełnione do wielokrotności
   16 (min. 192), bo U-Net czterokrotnie zmniejsza obraz o połowę (2⁴ = 16).
2. `volume_to_slabs(image)` daje `(Z, 3, Y', X')`, czyli jeden wycinek na warstwę.
3. Predykcja wszystkich warstw w paczkach i złożenie z powrotem w wolumen 3D (jak w Art. 11 Sec. 3.1).
4. `pad_info.crop(...)`, potem **Dice 3D na całym ROI**, tak samo jak w modelu 3D.

### Szkic pętli

```python
for epoch in range(num_epochs):
    train_ds.resample_epoch(seed=epoch)        # obowiązkowo przed każdą epoką
    model.train()
    for batch in train_loader:                 # shuffle=True
        logits = model(batch["image"].cuda())  # (B, 2, 192, 192)
        loss = dice_ce(logits, batch["mask"].cuda())
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    scheduler.step()

    model.eval()
    with torch.no_grad():
        for sample in val_loader:              # batch_size=1, collate_eval
            slabs = volume_to_slabs(sample["image"][0])            # (Z, 3, Y', X')
            pred = torch.cat([model(c.cuda()).argmax(1).cpu()
                              for c in slabs.split(32)])           # (Z, Y', X')
            pred = sample["pad_info"][0].crop(pred)
            ...                                                    # Dice 3D na orig_shape
```

---

## 4. Porównanie

| | 3D Res U-Net | 2.5D U-Net3+ |
|---|---|---|
| Wejście | `(1, 96, 96, 96)` | `(3, 192, 192)` |
| Etykieta | `(96, 96, 96)` | `(192, 192)`, środkowa warstwa |
| Epoka | 1000 losowych patchy | 12 690 warstw, rotowana pula bez kamienia |
| Kroki / epoka (przykład) | ~500 (batch 2) | ~1586 (batch 8) |
| Przed epoką | nic | `resample_epoch(epoch)` |
| Walidacja | sliding window 3D | warstwa po warstwie, złożenie w 3D |
| Miara | Dice 3D na całym ROI (identyczna dla obu, co pozwala uczciwie porównać modele) | |

---

## 5. Przebieg wielu epok

- Liczba epok w artykułach: 100 (Art. 11), 500 (Art. 8), 1000 (Art. 10), 2000 (Art. 15).
  **[do ustalenia]**
- Śledzimy dwie krzywe:
  - **strata treningowa:** zwykle spada przez cały czas;
  - **Dice walidacyjny:** rośnie, potem się wypłaszcza. Spadek przy dalej malejącej stracie
    treningowej oznacza **przeuczenie**.
- Używamy wag z **najlepszej epoki na walidacji** (`best.pt`), a nie z ostatniej.
  Opcjonalnie early stopping.
- `test` uruchamiamy raz, na końcu, dla ostatecznie wybranych modeli.

---

## 6. Stan implementacji (Wariant A, `src/training/`, `scripts/train.py`)

1. Funkcja straty: Dice (tylko kamień, batch Dice, smooth 1e-5) + Cross-Entropy, wagi 1:1.
2. AdamW, lr 1e-4, weight decay 1e-2, CosineAnnealingLR do 1e-6 (opcjonalnie MultiStepLR
   lub ReduceLROnPlateau), AMP, seed 42.
3. Zmierzone na RTX 5070: 3D (batch 2) ok. 100 s treningu i 33 s walidacji na epokę;
   2.5D (batch 16) ok. 410 s treningu i 95 s walidacji na epokę (przy batchu 8 czas epoki praktycznie ten sam).
   Liczba epok: ta sama dla wszystkich wariantów + early stopping (walidacja co 2 epoki, cierpliwość 15 rund = 30 epok; D12).
4. `val_dice` (wybór `best.pt`) = średni Dice po ROI z kamieniem. Zdrowe nerki oceniane są
   przez `fp_per_healthy_roi` i `healthy_roi_specificity`.

---

## Uwaga do cytowań

Wartości `fg_prob = 0.65`, `neg_to_pos_ratio = 1.5` i jitter ±32/±24 to własne hiperparametry.
Nie pochodzą z żadnego z artykułów Art. 8–15. W Art. 15 (Sec. IV-A) trzy kanały wejścia powstają
przez powielenie jednej warstwy, a idea sąsiednich warstw pochodzi z Art. 11.
