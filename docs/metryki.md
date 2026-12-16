# Metryki: co liczymy, jak to czytać i do czego służy

Stan na 2026-12-16. Kod: [src/training/metrics.py](../src/training/metrics.py),
[scripts/evaluate.py](../scripts/evaluate.py). Gdzie są wyniki: [plan_nauki.md](plan_nauki.md).

---

## 1. Jak powstaje wynik

1. **Jednostka oceny = jedna nerka (ROI).** Model dostaje całą nerkę (model 3D – okno przesuwne 96³
   z zakładką 50%; model 2.5D – warstwa po warstwie) i zwraca dla każdego woksela prawdopodobieństwo
   „kamień”.
2. **Próg 0,5** zamienia prawdopodobieństwo na decyzję tak / nie. Powstaje maska predykcji.
3. Maska predykcji jest porównywana z maską prawdziwą (adnotacją) – woksel po wokselu i kamień po
   kamieniu.
4. Wyniki wszystkich nerek zbioru testowego są agregowane do jednej liczby na metrykę, z 95% przedziałem
   ufności.

Woksel ma 0,75 × 0,75 × 1,25 mm = **0,703 mm³**.

### Cztery podstawowe liczby (dla każdej nerki)

| Skrót | Nazwa | Znaczenie |
|---|---|---|
| **TP** | true positive | woksel kamienia, który model zaznaczył – **trafienie** |
| **FP** | false positive | woksel zaznaczony przez model, który kamieniem nie jest – **fałszywe zaznaczenie** |
| **FN** | false negative | woksel kamienia, którego model nie zaznaczył – **przeoczenie** |
| TN | true negative | woksel tła, którego model słusznie nie zaznaczył (nie używamy – w nerce jest ich miliony, więc każda metryka oparta na TN byłaby zawsze bliska 1) |

### Kamień jako obiekt

Do metryk „obiektowych” maska jest dzielona na **kamienie** – grupy wokseli połączonych ze sobą ścianą,
krawędzią albo rogiem (**spójność 26**). Kamień jest **wykryty**, jeśli choć jeden woksel predykcji go
dotyka. Obiekt w predykcji jest **fałszywym alarmem**, jeśli nie dotyka żadnego woksela kamienia.

---

## 2. Gdzie są metryki i jak się nazywają

| Miejsce | Co zawiera |
|---|---|
| `eval/<zbiór>_<split>_<checkpoint>/summary.json` | wszystkie metryki zbiorcze jednej ewaluacji (z przedziałami ufności) |
| `eval/.../per_roi_metrics.csv` | te same liczby **dla każdej nerki osobno** (punkt 7) |
| `results.csv` (bieg), `plan_results.csv` (cały plan) | najważniejsze kolumny, jeden wiersz na ewaluację |
| Comet – Metrics | 33 metryki na ewaluację, nazwa: **`<zbiór>_<split>_<checkpoint>_<metryka>`** |

Przykład: `barlicki-main_test_best_loss_dice_pos_mean` = średni Dice (punkt 3.1) na teście Barlickiego
dla modelu z epoki o najniższym `val_loss`. Po każdym treningu jest 9 ewaluacji (3 zbiory × 3 modele),
czyli 9 × 34 = 306 metryk ewaluacji w eksperymencie.

| Część nazwy | Wartości |
|---|---|
| `<zbiór>` | `chinese`, `barlicki-main`, `barlicki-test_extra` |
| `<split>` | `test`; po wszystkich treningach także `all` (cały drugi zbiór) |
| `<checkpoint>` | `best_loss` (najniższy `val_loss`), `best_dicef1` (najwyższe `val_dice_f1`), `last` (ostatnia epoka) |

---

## 3. Jakość obrysu kamienia (metryki wokselowe)

Mierzą, **jak dokładnie** model zaznacza kamień – czy pokrywa go całego i nie wylewa się poza niego.

### 3.1 Cztery metryki

| Metryka | Wzór | Zakres / ideał | Co mówi |
|---|---|---|---|
| **Dice** | 2·TP / (2·TP + FP + FN) | 0–1, ideał 1 | ogólne pokrycie predykcji z kamieniem; najczęściej raportowana miara segmentacji. Dice 0,8 = „mniej więcej 80% wspólnej części” |
| **IoU** (Jaccard) | TP / (TP + FP + FN) | 0–1, ideał 1 | to samo co Dice, ale surowsze (zawsze ≤ Dice; IoU = Dice / (2 − Dice)); podawane dla porównania z artykułami, które go używają |
| **Precyzja** (precision) | TP / (TP + FP) | 0–1 | jaka część tego, co model zaznaczył, to naprawdę kamień. Niska precyzja = model „wylewa się” albo zaznacza coś obok |
| **Czułość** (recall) | TP / (TP + FN) | 0–1 | jaka część kamienia została zaznaczona. Niska czułość = model przeocza kamień albo zaznacza go tylko częściowo |

Precyzja i czułość wyjaśniają, **dlaczego** Dice jest niski: czy model zaznacza za dużo (niska precyzja),
czy za mało (niska czułość).

### 3.2 Dwa sposoby uśredniania

| Sufiks | Jak liczone | Kiedy używać |
|---|---|---|
| **`_pos_mean`** (np. `dice_pos_mean`) | metryka liczona osobno dla **każdej nerki z kamieniem**, potem średnia. Każda nerka waży tyle samo – nerka z kamieniem 3 mm liczy się tak jak nerka z kamieniem odlewowym | **główna liczba w tabelach.** Dobrze oddaje jakość dla typowego pacjenta, także z małym kamieniem. Zdrowe nerki są pominięte (Dice nerki bez kamienia jest nieokreślony – stąd `dice=nan` w logu) |
| **`_global`** (np. `dice_global`) | TP, FP i FN zsumowane po **wszystkich nerkach zbioru**, także zdrowych, potem jeden wzór | uzupełnienie. Duże kamienie ważą proporcjonalnie do objętości, a fałszywe zaznaczenia w zdrowych nerkach obniżają wynik |

Duża różnica między `dice_pos_mean` a `dice_global` mówi, że wynik zależy od wielkości kamieni – np. model
dobrze radzi sobie z dużymi kamieniami (wysoki `_global`), ale słabo z małymi (niski `_pos_mean`).

### 3.3 Przedział ufności: `_ci_low`, `_ci_high`

Dla metryk `_pos_mean` liczony jest **95% przedział ufności** metodą bootstrap: 2000 razy losujemy ze
zwracaniem **pacjentów** (obie nerki pacjenta zawsze razem – Art. 7) i liczymy średnią od nowa. Przedział
to zakres, w którym mieści się 95% tych średnich.

* Przedział mówi, jak bardzo wynik zależy od tego, którzy pacjenci trafili do testu.
* **Porównanie wariantów:** jeśli przedziały dwóch wariantów **się nie pokrywają**, różnica jest
  wiarygodna. Jeśli się mocno pokrywają (np. B: 0,78 [0,72; 0,83], C: 0,80 [0,74; 0,85]), nie można
  twierdzić, że C jest lepszy – różnica może być przypadkiem.
* Przy teście Barlickiego (29 pacjentów) przedziały będą szersze niż przy Chinese (39 pacjentów).

Metryki w Comet: `dice_pos_mean`, `dice_pos_ci_low`, `dice_pos_ci_high` i analogicznie `iou_`,
`precision_`, `recall_` (12 metryk) + `dice_global`, `iou_global`, `precision_global`, `recall_global`
(4 metryki).

---

## 4. Wykrywanie kamieni (metryki obiektowe, prefiks `obj_`)

Mierzą, czy model **znajduje** kamienie i czy **nie wymyśla** ich tam, gdzie ich nie ma – niezależnie
od tego, jak dokładnie obrysuje brzegi. Klinicznie to często ważniejsze niż Dice: przeoczony kamień albo
fałszywy alarm na zwapnieniu naczynia ma większe znaczenie niż obrys o 1 woksel za szeroki.

| Metryka | Definicja | Ideał | Jak czytać |
|---|---|---|---|
| `obj_n_gt_objects` | liczba kamieni w zbiorze (z adnotacji) | – | stała dla danego zbioru (Chinese test: 219, Barlicki test: 68, `test_extra`: 9); kontrola poprawności |
| `obj_n_detected_objects` | ile z nich model trafił (≥ 1 woksel) | = `n_gt_objects` | |
| **`obj_object_recall`** | wykryte / wszystkie kamienie | 1 | **czułość wykrywania**: jaki odsetek kamieni pacjentów model w ogóle zauważył |
| `obj_n_pred_objects` | ile obiektów zaznaczył model | ≈ `n_gt_objects` | dużo więcej niż kamieni = dużo fałszywych alarmów |
| **`obj_object_precision`** | obiekty trafiające w kamień / wszystkie zaznaczone obiekty | 1 | **precyzja wykrywania**: ile „alarmów” modelu jest prawdziwych |
| **`obj_object_f1`** | 2 · czułość · precyzja / (czułość + precyzja) | 1 | **jedna liczba łącząca wykrywanie i fałszywe alarmy** – wysoka tylko, gdy model znajduje kamienie i nie wymyśla nowych; każdy kamień liczy się tak samo (mały jak duży). Część kryterium `best_dicef1` |
| `obj_fp_per_roi` | fałszywe obiekty na nerkę (wszystkie nerki) | 0 | |
| `obj_fp_on_healthy_rois` | liczba fałszywych obiektów w nerkach **bez kamienia** | 0 | |
| **`obj_fp_per_healthy_roi`** | fałszywe obiekty na zdrową nerkę | 0 | ile „kamieni” model wymyśla u zdrowego pacjenta – zwapnienia naczyń, torbiele, szum |
| **`obj_healthy_roi_specificity`** | odsetek zdrowych nerek, w których model **niczego** nie zaznaczył | 1 | „czy zdrowy pacjent dostałby czysty wynik” |

**Pułapka:** czułości wykrywania nie wolno czytać osobno. Model, który zaznacza „wszystko”, ma czułość
bliską 1 – ale jednocześnie precyzję bliską 0 i tysiące fałszywych alarmów. Dokładnie tak wyglądały
próby z 3 epok (czułość 0,95, precyzja 0,00, 14 000 fałszywych obiektów na nerkę). Zawsze patrzymy na
parę `obj_object_recall` + `obj_object_precision` (albo `obj_fp_per_healthy_roi`).

---

## 5. Według wielkości kamienia (`small_`, `medium_`, `large_`)

Klasy wielkości z Art. 3 (Tab. 3), liczone z objętości:

| Klasa | Objętość | Średnica równoważna | Typowo |
|---|---|---|---|
| `small` | ≤ 28 mm³ | ≤ ok. 3,8 mm | drobne złogi; najtrudniejsze, w Barlickim najczęstsze |
| `medium` | 28–315 mm³ | ok. 3,8–8,4 mm | |
| `large` | > 315 mm³ | > ok. 8,4 mm | duże i odlewowe; w Chinese większość nerek |

| Metryka | Jak liczona | Do czego |
|---|---|---|
| `<klasa>_dice` | średni Dice nerek, których **największy** kamień należy do klasy | jakość obrysu w zależności od wielkości |
| `<klasa>_object_recall` | odsetek wykrytych kamieni danej klasy – **każdy kamień liczony osobno**, według własnej objętości | czy model znajduje małe kamienie |

**Najważniejsze dla hipotezy pracy:** zbiory różnią się głównie wielkością kamieni. Jeśli augmentacja
(C, D) poprawia odporność na zmianę szpitala, powinno to być widać przede wszystkim w
`small_object_recall` i `small_dice` na zbiorze **obcym**.

W `summary.json` przy każdej klasie są też liczebności (`n_rois`, `n_gt_objects`, `n_detected_objects`) –
klasa z 2–3 nerkami daje bardzo niepewny wynik.

---

## 6. Liczebność (`n_rois`, `n_positive_rois`)

Ile nerek oceniono i ile z nich ma kamień. Kontrola, że ewaluacja objęła cały zbiór (Chinese test: 75 /
46, Barlicki test: 58 / 39, `test_extra`: 12 / 7). W `summary.json` także `n_patients` (39 / 29 / 6) i
`n_healthy_rois`.

---

## 7. Wyniki dla każdej nerki: `per_roi_metrics.csv`

Jeden wiersz = jedna nerka. Służy do analiz, których nie ma w podsumowaniu – bez ponownego uruchamiania
modelu.

| Kolumna | Znaczenie |
|---|---|
| `patient_id`, `side` | pacjent i nerka (`L`, `R`; `single` – jedna nerka w ROI) |
| `has_stone` | czy nerka ma kamień według adnotacji |
| `gt_voxels`, `pred_voxels` | liczba wokseli kamienia: prawdziwa / zaznaczona |
| `tp`, `fp`, `fn` | trafione / fałszywe / przeoczone woksele |
| `gt_volume_mm3`, `pred_volume_mm3` | objętość kamienia: prawdziwa / zmierzona przez model (mm³) |
| `dice`, `iou`, `precision`, `recall` | metryki wokselowe tej nerki (puste dla zdrowej nerki) |
| `largest_component_mm3`, `size_category` | objętość i klasa największego kamienia |
| `n_gt_objects`, `n_detected_objects` | kamienie w nerce / wykryte |
| `n_pred_objects`, `n_tp_pred_objects`, `n_fp_objects` | obiekty zaznaczone / trafione / fałszywe |
| `gt_objects_<klasa>`, `detected_objects_<klasa>` | kamienie danej klasy wielkości / wykryte |

Przykładowe zastosowania:

* **analiza błędów** – posortować po `dice` i obejrzeć najgorsze nerki (np. torbiele, zwapnienia, nerki
  „weak”);
* **podział według tomografu / grubości warstwy / nerek „weak”** (Barlicki) – połączyć z manifestem po
  `patient_id` i `side`;
* **dokładność pomiaru objętości** – porównać `pred_volume_mm3` z `gt_volume_mm3` (ważne klinicznie,
  Art. 4 i 12);
* własne statystyki (np. test parowany między wariantami na tych samych nerkach).

---

## 8. Metryki treningu (`history.csv`, wykresy w Comet)

| Metryka | Kiedy | Znaczenie |
|---|---|---|
| `train_loss` | co epokę | strata treningowa (Dice + CE; w C suma dwóch widoków + 10·KL – dlatego wyższa) |
| `train_ce`, `train_dice_loss` | co epokę | składniki straty (w C średnio na widok) |
| `train_consistency` | co epokę | człon KL Wariantu C (w innych wariantach 0) |
| `lr` | co epokę | learning rate (cosine 1e-4 → 1e-6) |
| **`val_loss`** | co 2 epoki | Dice + CE na pełnych nerkach walidacji – **wybiera `best_loss.pt`**. Uwaga: Dice w nim jest liczony łącznie (ważony objętością), a duże kamienie to 98% (Chinese) / 81% (Barlicki) objętości kamieni walidacji – małe kamienie prawie na niego nie wpływają |
| **`val_dice_f1`** | co 2 epoki | `½ · (val_dice + val_object_f1)` – **wybiera `best_dicef1.pt`**; każda nerka i każdy kamień liczą się tak samo, fałszywe alarmy obniżają wynik |
| `val_object_precision`, `val_object_f1` | co 2 epoki | precyzja i F1 wykrywania kamieni na walidacji |
| `val_dice`, `val_dice_global` | co 2 epoki | Dice walidacji (`_pos_mean` i globalny) |
| `val_recall`, `val_precision` | co 2 epoki | czułość / precyzja wokselowa walidacji |
| `val_object_recall`, `val_fp_per_roi`, `val_healthy_specificity` | co 2 epoki | wykrywanie na walidacji |
| `aug_bucket`, `aug_reward` | co 2 epoki | Wariant D: aktywny koszyk i nagroda |
| `val_time_s`, `epoch_time_s` | | czasy |

W Comet dodatkowo `sys.gpu.*`, `sys.ram.*` – obciążenie i pamięć GPU, RAM, CPU (automatycznie).

Jak czytać krzywe: `train_loss` powinien spadać cały czas; `val_loss` spada, potem się wypłaszcza. Gdy
`train_loss` dalej spada, a `val_loss` zaczyna rosnąć – przeuczenie (early stopping zatrzyma trening po
100 epokach, jeśli ani `val_loss`, ani `val_dice_f1` się nie poprawi). Warto też patrzeć, czy w epoce `best_loss` nie spada wyraźnie `val_object_recall`
(ryzyko „ostrożnego” modelu – P5).

---

## 9. Które liczby do pracy

| Pytanie | Metryki |
|---|---|
| Jak dobrze model segmentuje we własnym szpitalu? | `<własny>_test_best_loss_dice_pos_mean` (i `_best_dicef1_`) z przedziałem ufności |
| **Ile traci w obcym szpitalu?** | różnica `<własny>_test_best_loss_dice_pos_mean` − `<obcy>_test_best_loss_dice_pos_mean` |
| **Który wariant augmentacji najmniej traci?** | ta różnica dla A, B, C, D (+ przedziały ufności) |
| Czy pomaga na małych kamieniach? | `<obcy>_test_best_dicef1_small_object_recall`, `_small_dice` |
| Czy nie rośnie liczba fałszywych alarmów? | `<obcy>_test_best_dicef1_obj_fp_per_healthy_roi`, `_obj_healthy_roi_specificity` |
| Czy wybór epoki pomaga na obcym zbiorze? Które kryterium wyboru jest lepsze? | `..._test_best_loss_...` vs `..._test_best_dicef1_...` vs `..._test_last_...` |
| Jak model działa przy warstwie 5 mm? | `barlicki-test_extra_test_best_loss_...` (tylko 12 nerek – wynik orientacyjny) |

W Comet: widok projektu → filtr po tagu `plan3d` → kolumny z wybranymi metrykami (tabela porównawcza
8 biegów) albo wykres słupkowy jednej metryki dla wszystkich biegów.
