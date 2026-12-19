# Augmentacje: Warianty A, B, C, D

Stan na 2026-12-15. Kod: [src/training/augmentations.py](../src/training/augmentations.py),
integracja z treningiem: [src/training/trainer.py](../src/training/trainer.py),
rysunki: [scripts/visualize_augmentations.py](../scripts/visualize_augmentations.py),
testy: [tests/test_augmentations.py](../tests/test_augmentations.py).
Lista problemów i decyzji: [problemy_trening.md](problemy_trening.md).

Oznaczenia źródeł: **[Art. N]** – z artykułu; **[własne]** – nasz wybór (artykuły nie podają
wartości albo dotyczą innego ustawienia).

---

## 1. Uruchamianie

```powershell
python scripts\train.py --model resunet3d --variant A          # bez augmentacji
python scripts\train.py --model resunet3d --variant B          # klasyczne
python scripts\train.py --model resunet3d --variant C          # B + GIN + IPA, strata z Art. 15 Eq. 3
python scripts\train.py --model resunet3d --variant C --no-c-classic   # sam GIN + IPA
python scripts\train.py --model resunet3d --variant C --no-ipa         # B + sam GIN
python scripts\train.py --model resunet3d --variant D --val-every 5    # BucketAugment, K = 5 epok
python scripts\visualize_augmentations.py                              # odświeża rysunki w figures/
python scripts\measure_gin_contrast.py                                 # ile kontrastu kamienia zostaje po GIN+IPA
```

To samo działa dla `--model unet3plus25d`. Dodatkowe opcje: `--lowres-prob`, `--gin-layers`,
`--gin-channels`, `--gin-kernels`, `--ipa-spacing`, `--bucket-count`, `--bucket-ops`, `--bucket-intensity-scale`,
`--aug-seed`, `--consistency-weight`. Pełna konfiguracja augmentacji (wszystkie zakresy,
a dla D wylosowane koszyki) zapisuje się w `config.json` biegu (klucz `augmentation`).

---

## 2. Co wchodzi do modelu

![Wejście modeli](../figures/aug_model_inputs.png)

| | 3D Res U-Net | 2.5D U-Net3+ |
|---|---|---|
| Obraz | `(B, 1, 96, 96, 96)` – patch z ROI nerki | `(B, 3, 192, 192)` – warstwy z−1, z, z+1 |
| Maska | `(B, 96, 96, 96)`, 1 = kamień | `(B, 192, 192)` – tylko warstwa z |
| Intensywność | okno HU [−200, 1000] → [0, 1] (`minmax`) | to samo |
| Woksel | 0,75 × 0,75 × 1,25 mm | 0,75 × 0,75 mm w płaszczyźnie |

Czarne pola w 2.5D to dopełnienie ROI do 192 × 192 (−1024 HU → 0). Augmentacja działa **po**
wycięciu patcha i normalizacji, na całym batchu na GPU, tuż przed wejściem do sieci.

---

## 3. Zasady wspólne dla B, C, D

1. **Tylko trening.** Augmenter wywołuje wyłącznie `Trainer._train_step`; walidacja i test nigdy
   przez niego nie przechodzą [Art. 7 Sec. 2.4].
2. **Najpierw geometria, potem intensywność.** Wszystkie przekształcenia przestrzenne próbki
   (obrót, zoom, przesunięcie, deformacja) są składane w **jedno** próbkowanie – mniej
   interpolacji, mniej rozmycia małych kamieni [własne].
3. **Obrót i zoom w milimetrach**, nie w wokselach, więc anizotropowy woksel 3D
   (1,25 mm w z) nie zniekształca obrotu [własne].
4. **Obraz:** interpolacja liniowa; obszar spoza patcha wypełniony minimum patcha (powietrze /
   dopełnienie). **Maska:** najbliższy sąsiad, zawsze zostaje binarna [własne].
5. **Ochrona małych kamieni** (punkt F6): jeśli po przekształceniu przestrzennym w masce próbki
   nie ma już kamienia, a przed nim był, ta próbka wraca do wersji sprzed przekształcenia
   [własne]. Ważne dla Barlickiego (kamienie od 4 wokseli).
6. **Powtarzalność:** osobny generator na GPU, ziarno `--aug-seed` (domyślnie `--seed`).
7. **Koszt:** 8–34 ms na batch, wobec 190–470 ms kroku sieci (tabela w punkcie 8).

---

## 4. Wariant A – bez augmentacji

Model widzi dokładnie obraz z punktu 2. Punkt odniesienia dla pozostałych wariantów.

---

## 5. Wariant B – klasyczne losowe augmentacje 3D

![Wariant B](../figures/aug_variant_B.png)

Każda transformacja jest losowana **niezależnie dla każdej próbki** z podanym
prawdopodobieństwem p; parametr losowany jednostajnie z zakresu.

| Transformacja | Jak działa | p | Zakres | Źródło |
|---|---|---|---|---|
| Odbicie L–P | odwrócenie osi x (obraz + maska), bez interpolacji | 0,5 | – | typ: Art. 3 Sec. 3.1.5, Art. 2 Sec. III-E, Art. 4, Art. 7; p [własne] |
| Obrót | 3D: wokół osi x, y, z; 2.5D: w płaszczyźnie | 0,5 (razem ze skalą) | ±10° | Art. 3 Sec. 3.1.5, Art. 7 |
| Skala (zoom) | jednakowa we wszystkich osiach | jw. | 0,9–1,1 | [własne] (Art. 2: ±0,75%, Art. 8: 1–2) |
| Deformacja elastyczna | gładkie pole przesunięć: szum U(−1, 1) wygładzony filtrem Gaussa σ = 7 wokseli × siła (jak MONAI `RandElastic`) | 0,2 | 3D: 100–200 (≈ 0,5–1 woksela), 2D: 30–60 (≈ 0,7–1,4 piksela) | typ: Art. 15 Sec. IV-A; wartości [własne] |
| Jasność | `x · f` | 0,15 | f ∈ 0,9–1,1 | typ: Art. 15 Sec. IV-A; wartości [własne] |
| Kontrast | `(x − średnia) · f + średnia` | 0,15 | f ∈ 0,75–1,25 | typ: Art. 15; wartości [własne] |
| Gamma | `((x − min)/zakres)^γ · zakres + min` | 0,15 | γ ∈ 0,7–1,5 | typ: Art. 15; wartości [własne] |
| Szum gaussowski | `x + N(0, σ)` | 0,15 | σ ∈ 0–0,03 (≈ 0–36 HU) | typ: Art. 15; wartości [własne] |
| Rozmycie | filtr Gaussa | 0,1 | σ ∈ 0,5–1 woksela | typ: Art. 8 (smoothing); wartości [własne] |
| Gruba warstwa\* | 3D: uśrednienie w z do D/f warstw i powrót; 2.5D: filtr pudełkowy przez kanały z−1, z, z+1 (waga 1/f dla z, (f−1)/(2f) dla sąsiadów) | **0** (wyłączone) | f ∈ 1–2 | [własne] – decyzja D5 |

\* Symulacja grubszych warstw nie pochodzi z artykułów. Celuje w największą zmierzoną różnicę
Chinese ↔ Barlicki (warstwy 2,5 mm: 46% vs 87% badań, maks. HU kamienia 1380 vs 707).
Włączenie: `--lowres-prob 0.2` (przykładowo).

**Uwagi.** Zakresy intensywności są celowo umiarkowane: miąższ nerki ma w naszej skali ok. 0,19,
a kamień 0,3–1,0; zakresy z Art. 8 (Tab. I) byłyby tu niszczące (punkt 7.3). Na rysunku przy
gamma = 1,5 obraz 3D ciemnieje, bo gamma jest liczona względem min–maks próbki, a maksimum to
jasny kamień.

---

## 6. Wariant C – przyczynowa augmentacja GIN + IPA [Art. 15]

![Wariant C](../figures/aug_variant_C.png)

Idea [Art. 15 Sec. III-A]: obraz = treść (kształt anatomii) + sposób akwizycji (jak tkanki
przekładają się na wartości pikseli). Jeżeli losowo zmieniamy „akwizycję”, sieć nie może opierać
się na konkretnych intensywnościach i teksturach, tylko na kształcie.

### 6.1 GIN – Global Intensity Non-linear augmentation [Sec. III-B, Eq. 4]

0. Obraz jest standaryzowany osobno dla każdej próbki (średnia 0, odchylenie 1), jak skany w
   Art. 15 Sec. IV-A; po GIN wraca do pierwotnej średniej i odchylenia (szczegół 6.5).
1. Dla **każdego obrazu w każdej iteracji** losowana jest nowa, płytka sieć splotowa `g_Net`:
   4 warstwy, 2 kanały ukryte [Tab. III], wagi z N(0, 1) [Sec. III-B], Leaky ReLU między
   warstwami, bez zmniejszania rozdzielczości.
2. Mieszanie z oryginałem: `alpha · g_Net(x) + (1 − alpha) · x`, `alpha ~ U(0, 1)` [Eq. 4].
3. Wynik jest przeskalowywany do tej samej normy Frobeniusa co `x` („energia” obrazu) [Eq. 4].

Efekt: tkanki dostają nowe, nieliniowe odwzorowanie jasności, czasem odwrócone (ciemny kamień
na jasnym tle), a kształty zostają.

| Parametr | Wartość | Źródło |
|---|---|---|
| Liczba warstw | 4 | Art. 15 Tab. III |
| Kanały ukryte | 2 | Art. 15 Tab. III |
| Rozmiar jądra | **1** (każdy woksel przekształcany niezależnie) | „małe pole recepcyjne” Sec. III-B; wybór 1 [własne], decyzja 2026-12-15, punkt 6.5 |
| Nachylenie Leaky ReLU | 0,2 | [własne] – artykuł nie podaje |

### 6.2 IPA – Interventional Pseudo-correlation Augmentation [Sec. III-C, Eq. 6]

1. Mapa `b ∈ [0, 1]`: losowe wartości U(0, 1) w punktach kontrolnych siatki co **1/4 długości
   obrazu**, interpolowane kubicznym B-splajnem – gładkie, nisko-częstotliwościowe pole
   [Sec. III-C-5, Fig. 5-B].
2. Dwa niezależne wyniki GIN, `g1(x)` i `g2(x)`, mieszane przestrzennie:
   `T1 = g1 · b + g2 · (1 − b)`, a drugi widok przez zamianę `b ↔ 1 − b`:
   `T2 = g1 · (1 − b) + g2 · b` [Eq. 6].

Efekt: różne części obrazu dostają różne „akwizycje”, co zrywa pozorne korelacje między
wyglądem kamienia a wyglądem tła (np. kości, naczyń) [Sec. III-C-1].

### 6.3 Strata [Eq. 3, Sec. III-D]

```
L = Lseg(f(T1 x), y) + Lseg(f(T2 x), y) + 10 · KL( p(y | T1 x) || p(y | T2 x) )
```

* `Lseg` = Dice + CE, jak w pozostałych wariantach [Sec. III-D];
* waga KL = 10 [Sec. III-D] (`--consistency-weight` zmienia);
* oba widoki idą do sieci w **jednym** przejściu (`cat([T1, T2])`); przy InstanceNorm próbki się
  nie mieszają. W `history.csv` kolumny `train_ce` / `train_dice_loss` to średnia z dwóch widoków,
  `train_loss` to pełne L (dlatego jest wyższe niż w A/B/D).

**Siła członu KL – pomiar (2026-12-15, D13).** Krótki trening 3D Wariantu C (6 epok po 300 patchy, Chinese):
`10·KL` stanowił **1–3% całej straty** (KL ≈ 0,001–0,008 przy `Lseg(T1) + Lseg(T2)` ≈ 1,1–2,3); w 1 epoce 2.5D –
ok. 6%. KL jest uśredniany po wszystkich wokselach, a w tle obie predykcje są zgodne (KL ≈ 0), więc człon
**nie dominuje** i nie ściąga sieci do przewidywania samego tła. Ryzyko jest odwrotne: przy małych kamieniach
sygnał zgodności z okolicy kamienia jest „rozcieńczony” setkami tysięcy wokseli tła i może być za słaby.
Propozycja: zostawić **λ = 10** (Art. 15) i monitorować `train_consistency` w `history.csv`. Alternatywy na
później (AB8): λ = 1 lub 30; KL uśredniany tylko w nerce albo w okolicy, gdzie któraś z predykcji ma p > 0,1
(własne – wzmacnia zgodność przy kamieniu, nie jest w artykule); stopniowe zwiększanie λ w pierwszych epokach
(własne; przy obecnej skali KL raczej niepotrzebne).

### 6.4 Nasze adaptacje (nie z artykułu)

| Adaptacja | Dlaczego |
|---|---|
| **C = B + GIN/IPA** domyślnie; `--no-c-classic` daje sam GIN/IPA | W Art. 15 (Sec. IV-A) klasyczne augmentacje były zawsze włączone, także w modelu bazowym. Decyzja D2 |
| Geometria z B **przed** GIN, wspólna dla T1 i T2 | KL wymaga, żeby oba widoki były wyrównane woksel w woksel |
| **3D:** GIN na Conv3d, mapa IPA jako trójwymiarowy B-splajn | Art. 15 jest 2D. Decyzja D7 |
| **Jądra GIN = 1** zamiast „małych” {1, 3} | Jądra 3×3×3 zacierają małe kamienie (punkty 6.5 i 6.7). Ablacja: `--gin-kernels 1 3` |
| **Standaryzacja próbki przed GIN** i powrót do skali po | Bez niej GIN na danych ≥ 0 degeneruje do ±x (punkt 6.5); Art. 15 też podawał dane o średniej 0 |
| **2.5D:** ta sama losowa sieć GIN stosowana osobno do każdej z 3 warstw | Kanały to sąsiednie warstwy jednego badania (jedna „akwizycja”); w Art. 15 3 kanały były kopiami jednej warstwy, więc tam to jest równoważne. Mapa IPA wspólna dla 3 warstw. Decyzja D7 |
| Normalizacja `minmax` zamiast z-score | Spójnie z A/B/D; Eq. 4 działa dla dowolnej skali. Decyzja D3 |
| **2.5D: batch 8 dla wszystkich wariantów** (A, B, C, D) zamiast 16 z Art. 2 | W C 2 widoki × 16 slabów nie mieszczą się w 8 GB VRAM (krok 15 s). Żeby warianty różniły się **tylko augmentacją**, wszystkie mają batch 8: ta sama liczba kroków na epokę (wtedy 1586, od D18 500) i tyle samo różnych slabów na krok (8). Czas epoki A się nie zmienia (6,3 vs 6,2 min). Akumulację gradientu odrzucono jako dodatkową różnicę w sposobie nauki (D11). 3D: batch 2 we wszystkich wariantach (C: 4 widoki, 3,6 GB) |

Na rysunku obrazy po GIN są wyświetlane w oknie percentyli 0,5–99,5 każdego obrazu, bo GIN
zmienia zakres wartości. Rysunek pokazuje sam GIN/IPA, bez B.

**Zagrożenia adaptacji 3D / 2.5D (D7, zatwierdzone 2026-12-15 – do opisu w pracy):**

1. **Brak walidacji w literaturze.** Art. 15 sprawdzał GIN + IPA wyłącznie w 2D (obrazy 192 × 192, CT → MRI,
   duże narządy). Wersja 3D i sposób użycia w 2.5D to nasze rozszerzenie; ich skuteczność pokażą dopiero
   nasze wyniki – nie można jej zakładać na podstawie artykułu.
2. **Anizotropowa mapa IPA w 3D.** Punkty kontrolne są co 1/4 patcha w każdej osi (24 woksele), a woksel ma
   1,25 mm w z i 0,75 mm w płaszczyźnie, więc odstęp to 30 mm w z i 18 mm w płaszczyźnie – „plamy” różnych
   akwizycji są wydłużone w osi z. W 2D artykułu mapa była izotropowa.
3. **Założenie „jedna akwizycja na slab” w 2.5D.** Trzy warstwy slabu dostają tę samą losową sieć GIN i tę
   samą mapę IPA. To fizycznie uzasadnione (jedno badanie), ale oznacza, że model 2.5D nigdy nie widzi różnic
   wyglądu między sąsiednimi warstwami – w artykule ten przypadek nie występował (3 kanały były kopiami).
4. **Różnica 3D vs 2.5D w praktyce dotyczy tylko IPA.** Przy jądrze 1 GIN działa punktowo, więc „GIN 3D”
   i „GIN 2D” to ta sama krzywa jasności; różnią się kształtem mapy IPA (3D: plamy także w z; 2.5D: jedna mapa
   na trzy warstwy). Porównując modele 3D i 2.5D w Wariancie C, różnicę augmentacji trzeba uwzględnić.
5. **Wariant C przetwarza 2× więcej obrazów na krok** niż A/B/D (dwa widoki tego samego slabu / patcha) przy tej
   samej liczbie różnych przykładów i kroków – to część metody (Eq. 3), nie różnica w sposobie nauki. Batch 8
   w 2.5D (zamiast 16 z Art. 2) jest wspólny dla wszystkich wariantów (D11).

### 6.5 Jądra GIN i standaryzacja – pomiar i decyzja (2026-12-15)

**Problem 1 – jądra 3×3×3 niszczą małe kamienie.** Pierwsza wersja losowała w każdej warstwie
jądro 1 albo 3. Losowe jądro 3×3×3 ma rozmiar porównywalny z kamieniem (4–150 wokseli), więc
działa jak przypadkowy filtr krawędziowy: ze zwartej plamki robi pierścień albo ją rozmazuje.
Art. 15 testował tylko duże narządy w 2D, gdzie ten efekt to jedynie zmiana tekstury.
Stara wersja rysunku: [aug_variant_C_stara_wersja_art15_jadra_1_3.png](../figures/aug_variant_C_stara_wersja_art15_jadra_1_3.png)
(jądra {1, 3}, jeszcze bez standaryzacji z problemu 2).

**Problem 2 – bez standaryzacji GIN z jądrem 1 nic nie robi.** `g_Net` nie ma wyrazu wolnego,
więc jest funkcją dodatnio jednorodną (g(c·x) = c·g(x)). Na obrazie o wartościach ≥ 0 (nasza skala
`minmax`) każda taka funkcja kawałkowo liniowa to po prostu k·x, a normalizacja energii zostawia
±x – sprawdzone: 100% losowań. Art. 15 podawał do GIN skany o średniej 0 (Sec. IV-A); wtedy
„załamanie” krzywej wypada w środku zakresu intensywności i przekształcenie jest naprawdę
nieliniowe. Dlatego GIN standaryzuje każdą próbkę przed Eq. 4 i wraca do jej skali po (poprawka
zgodna z artykułem; powrót do skali wejścia – nasz szczegół, żeby skala była taka jak w A/B/D).

**Pomiar** (`python scripts\measure_gin_contrast.py`; 40 próbek z kamieniem × 25 losowań, Chinese
train; kontrast = |średnia kamienia − średnia pierścienia 2 wokseli| / odchylenie obrazu, T1 vs
oryginał; po poprawce standaryzacji):

| Model | Jądra GIN | Mediana zachowanego kontrastu | Kontrast < 25% | < 10% | Kamień ciemniejszy od otoczenia | GIN zmienia wygląd (\|r\| < 0,99) |
|---|---|---:|---:|---:|---:|---:|
| 3D | {1, 3} | 0,65 | 18,0% | 7,6% | 25,0% | 87,6% |
| 3D | **{1}** | 1,00 | **3,9%** | 1,8% | 6,5% | 33,3% |
| 2.5D | {1, 3} | 0,83 | 11,8% | 3,6% | 18,1% | 79,6% |
| 2.5D | **{1}** | 1,00 | **2,7%** | 1,2% | 6,5% | 30,8% |

Przed poprawką standaryzacji (dla porządku): 3D {1, 3} – 28,8% losowań z kontrastem < 25%;
{1} – formalnie 6,3%, ale tylko dlatego, że GIN zwracał ±oryginał.

**Decyzja: jądro 1** (opcja 1). Koszt: GIN zmienia tylko odwzorowanie jasności, a nie teksturę,
i wyraźnie zmienia wygląd w ok. 1/3 losowań (zamiast ~85%); resztę różnorodności daje IPA
i Wariant B (szum, rozmycie). Zysk: kamień prawie zawsze zostaje widoczny, więc etykieta pozostaje
„do nauczenia”. Odstępstwo od artykułu – opisać w pracy z tą tabelą.

**Opcje odłożone na później** (do ablacji albo gdyby C z jądrem 1 okazał się za słaby):

| Opcja | Jak uruchomić / co zrobić | Za | Przeciw |
|---|---|---|---|
| 2. Jądra {1, 3} tylko w 2.5D, w 3D jądro 1 | `--gin-kernels 1 3` dla biegu 2.5D | W 2.5D strata kontrastu mniejsza (11,8% < 25%), zachowana zmiana tekstury | Nadal ~1 na 8 losowań z zatartym kamieniem; modele 3D i 2.5D różniłyby się augmentacją |
| 3. Jak w pierwszej wersji, jądra {1, 3} | `--gin-kernels 1 3` | Najbliżej „małych pól recepcyjnych” z Art. 15, największa różnorodność | 3D: 18% losowań z zatartym kamieniem (szum w etykietach). **Dobra ablacja do pracy**: pokazuje, że jądra 3×3×3 szkodzą małym obiektom |
| 4. Strażnik kontrastu | do zaimplementowania: losowanie, w którym kamień traci > 75% kontrastu, jest powtarzane albo zastępowane oryginałem | Fizycznie uzasadnione – w prawdziwym tomografie kamień zawsze odróżnia się od miąższu; pozwala zachować jądra 3 | Własna reguła spoza artykułu; wymaga maski w GIN i wybiórczo „ułatwia” próbki z kamieniem |
| 5. Jądra 1×3×3 w 3D | do zaimplementowania (jądro tylko w płaszczyźnie) | Zmiana tekstury w płaszczyźnie, mniejsze rozmazanie w z | Własna modyfikacja; nadal ryzyko pierścieni przy małych kamieniach |

---

### 6.6 Jakie obrazy daje GIN z jądrem 1 – rodzina przekształceń (analiza 2026-12-15)

Z jądrem 1 i bez wyrazu wolnego losowa sieć GIN jest dla każdego woksela funkcją
„jasność wejściowa → wyjściowa” w kształcie **łamanej z jednym załamaniem w średniej jasności
patcha** (po standaryzacji zero = średnia). W naszych patchach średnia leży między tłuszczem
a miąższem, więc tłuszcz (i płyn, np. torbiel) jest na jednym ramieniu, a miąższ i kamień na
drugim. Jedno losowanie GIN = wybór dwóch nachyleń (znak i stosunek); mieszanie z α przyciąga
oba do 1 (oryginał). **Kamień i miąższ są zawsze na tym samym ramieniu**, więc ich kontrast może
się przeskalować albo odwrócić, ale sama krzywa go nie zaciera.

IPA miesza dwie takie łamane gładką mapą: nachylenia zmieniają się płynnie w przestrzeni, ale
lokalnie obraz nadal należy do jednego z pięciu typów.

| Typ | Wygląd | Sam GIN (200 000 losowań) | GIN + IPA, okolica kamienia, 41 R (2000 losowań) |
|---|---|---:|---:|
| ≈ oryginał | oba nachylenia dodatnie, stosunek 0,8–1,25 | 50,0% | 54,8% |
| Kolejność jak w CT, inny kontrast tłuszczu | kamień jasny, tłuszcz ciemny, stosunek nachyleń < 0,8 lub > 1,25 | 34,8% | 33,5% |
| Λ | miąższ najjaśniejszy, kamień i tłuszcz ciemne | 6,4% | 5,6% |
| U | miąższ najciemniejszy, kamień i tłuszcz jasne | 6,5% | 4,9% |
| Negatyw | kamień ciemny, tłuszcz jasny | 2,4% | 1,3% |

* Stosunek nachyleń (tłuszcz / miąższ) przy kolejności jak w CT: percentyle 10/25/50/75/90 =
  0,52 / 0,87 / 1,00 / 1,15 / 1,93.
* Przy α < 0,2 (20% losowań) 91% wyników to „≈ oryginał”.
* Kamień ciemniejszy od otoczenia (Λ + negatyw): ok. 7–9% – zgodnie z pomiarem w 6.5.
* Wniosek: Wariant C „interweniuje” w ok. 45% obrazów; reszta to praktycznie oryginały (w C = B +
  GIN/IPA nadal z augmentacjami B). Art. 15 Tab. IV: zastąpienie 25–75% obrazów GIN oryginałami nie
  dawało istotnej różnicy – ta proporcja mieści się w tym, co autorzy sprawdzili.
* Na rysunku `figures/aug_variant_C.png` i w analizie torbieli (41 R) losowania z odwróconym
  kamieniem były **celowo nadreprezentowane** (4 na 9) – naturalnie to ok. 7%.

**Decyzja 2026-12-15:** zostaje jądro 1 bez zmian; do ponownego rozważenia po wynikach.
Pokrętła na wypadek, gdyby C dawał za mało różnorodności:

| Pokrętło | Efekt | Źródło / uwagi |
|---|---|---|
| α ~ U(0,5; 1) zamiast U(0, 1) | mniej obrazów ≈ oryginał | Art. 15 Tab. IV testował inne rozkłady α (Beta) bez istotnej poprawy; zakres własny |
| Mniejsze nachylenie Leaky ReLU (np. 0,01 zamiast 0,2) | ostrzejsze załamanie, częściej wyraźnie inna krzywa | 0,2 to nasz wybór – artykuł nie podaje |
| Losowe przesunięcie punktu załamania (losowa stała dodana przed siecią) | załamanie nie zawsze w średniej patcha; bogatsza rodzina krzywych | własny pomysł; ryzyko: załamanie między miąższem a kamieniem może zatrzeć kontrast kamienia – trzeba by zmierzyć `scripts/measure_gin_contrast.py` |

Analiza torbieli (41 R, dane Barlickiego – rysunki tylko lokalnie w
`datasets/barlicki/analizy_augmentacji/`): torbiel w natywnym CT ma kontrast ok. 15× słabszy od
kamienia (−0,21 vs +3,25 odchylenia patcha) i GIN+IPA ten stosunek zachowuje (mediana 0,065,
p95 0,12); „torbiel podobna do kamienia” w 0,7% losowań i tylko wtedy, gdy kamień prawie
zniknął. Decyzja: odwrócenia kontrastu zostają (opcja A); torbiele sprawdzić w analizie błędów
(41 R, 86 L, 203 L).

### 6.7 Czym jest „jądro” i dlaczego GIN trzeba było dostosować do małych obiektów

#### Słowniczek

* **Splot (konwolucja)** – operacja, w której dla każdego woksela liczymy nową wartość jako
  **ważoną sumę** tego woksela i jego sąsiadów.
* **Jądro (kernel, filtr)** – zestaw tych wag. Jądro „przesuwa się” po całym obrazie i w każdym
  miejscu liczy tę samą ważoną sumę.
* **Rozmiar jądra** – ilu sąsiadów bierze udział w sumie:
  * **1** (1×1×1): jedna waga – nowa wartość woksela = waga × jego stara wartość; sąsiedzi nie mają
    wpływu. To zwykła zmiana jasności, punkt po punkcie;
  * **3** (3×3×3 w 3D, 3×3 w 2D): 27 (albo 9) wag – nowa wartość = ważona suma woksela i jego
    26 (albo 8) sąsiadów. To już filtr przestrzenny: może rozmywać, wyostrzać, wykrywać krawędzie.
* **Liczba jąder w warstwie = liczba kanałów.** Warstwa z 1 kanału na 2 kanały ma 2 jądra, z 2 na 2
  – 4 jądra. Nasz GIN ma kanały 1 → 2 → 2 → 2 → 1, czyli 2 + 4 + 4 + 2 = **12 jąder** na jedną losową
  sieć (Art. 15 Tab. III: 4 warstwy, 2 kanały ukryte). **Tego nie zmienialiśmy.** Zmieniliśmy
  **rozmiar** jąder: z „1 albo 3” na „zawsze 1”. Liczba losowych wag w sieci: jądro 1 → 12,
  jądro 3 → 108 (2D) / 324 (3D).
* **Pole recepcyjne** – z jak dużego otoczenia pochodzi informacja o jednym wokselu wyjścia. Każda
  warstwa z jądrem 3 poszerza je o 1 woksel w każdą stronę: 4 warstwy → **9 × 9 × 9 wokseli**, czyli
  6,75 × 6,75 mm w płaszczyźnie i 11,25 mm w osi z. Z jądrem 1 pole recepcyjne to **1 woksel**.

#### Przykład liczbowy (1D, wartości po standaryzacji: tło 0, kamień 1)

Profil przez mały kamień szeroki na 2 woksele: `[0, 0, 1, 1, 0, 0]` (kamień = pozycje 3–4).

* **Jądro 1**, losowa waga −1,3 → `[0, 0, −1,3, −1,3, 0, 0]`. Kamień jest dokładnie tam, gdzie był,
  ma ten sam kształt, tylko jest ciemny zamiast jasny. Etykieta nadal pasuje idealnie.
* **Jądro 3**, losowe wagi `[0,9; −1,2; 0,7]` (wartość = 0,9·lewy − 1,2·środek + 0,7·prawy):
  `[0, 0,7, −0,5, −0,3, 0,9, 0]`. **Najjaśniejsze są teraz woksele obok kamienia** (0,7 i 0,9 –
  według maski to tło), a sam kamień jest ciemniejszy od nich. Powstaje jasny **pierścień** wokół
  ciemnego środka. Etykieta mówi „kamień w środku”, a obraz pokazuje „coś jasnego dookoła”.
* Ten sam filtr na **dużym** obiekcie (np. 50 wokseli o wartości 1): w środku obiektu każdy woksel ma
  sąsiadów też równych 1, więc wartość = 0,9 − 1,2 + 0,7 = **0,4** wszędzie we wnętrzu. Obiekt dalej
  jest jednolitą plamą wyraźnie różną od tła; filtr zmienił tylko wąski brzeg (1 woksel). **Dla
  dużego narządu jądro 3 to zmiana tekstury i krawędzi, dla małego kamienia – zniszczenie jego obrazu**,
  bo mały kamień w całości jest „brzegiem”.
* W 3D jest gorzej: jądro ma 27 losowych wag N(0, 1), a odpowiedź wewnątrz jednolitego obszaru to ich
  suma – losowa, czasem bliska zeru (kamień „znika”), a odpowiedź na brzegach zależy od różnic wag
  (krawędzie wychodzą mocno). Po 4 takich warstwach mieszane jest otoczenie 9 × 9 × 9.

#### Porównanie z rozmiarem obiektów

Średnica kuli o tej samej objętości `d = (6V/π)^(1/3)`; woksel 0,75 × 0,75 × 1,25 mm.

| Obiekt | Objętość | Średnica | W wokselach (płaszczyzna / z) |
|---|---:|---:|---:|
| Kamień Chinese – mediana | 64,7 mm³ | 5,0 mm | 6,6 / 4,0 |
| Kamień Chinese – 10. percentyl | 3,5 mm³ | 1,9 mm | 2,5 / 1,5 |
| Kamień Barlicki – mediana | 40,8 mm³ | 4,3 mm | 5,7 / 3,4 |
| Kamień Barlicki – 10. percentyl | 7,0 mm³ | 2,4 mm | 3,2 / 1,9 |
| Pole recepcyjne GIN, 4 warstwy z jądrem 3 | – | 6,75 mm / 11,25 mm | **9 / 9** |
| Nerka (dla porównania) | ok. 150 ml | ok. 66 mm | ok. 88 / 53 |

Typowy kamień jest **mniejszy od pola recepcyjnego** GIN z jądrem 3 – losowy filtr „widzi” cały kamień
razem z otoczeniem naraz. Art. 15 testował GIN na wątrobie, nerkach, śledzionie, sercu i prostacie
(obrazy 2D 192 × 192) – obiektach wielokrotnie większych niż 9 pikseli, dla których to był tylko
efekt tekstury (Fig. 3: obraz wygląda jak płaskorzeźba).

![GIN: jądro 1 vs jądro 3](../figures/aug_gin_jadro_1_vs_3.png)

Rysunek (`aug_gin_jadro_1_vs_3.png`, sam GIN bez IPA, prawdziwy mały kamień z Chinese train,
96 wokseli): z jądrem 1 profil przez kamień zostaje jednym pikiem (w #3 – odwróconym, ale nadal
dokładnie w miejscu kamienia); z jądrem 3 pik rozpada się na pik i dołek (#2), dołek wypada obok
kamienia (#3) albo ginie w podbitym szumie (#4).

#### Jak bardzo rozmiar jądra wpływa na wyniki

* **Na dane treningowe – zmierzone** (6.5, po poprawce standaryzacji): odsetek losowań, w których
  kamień traci > 75% kontrastu – 3D: **18,0%** (jądra {1, 3}) vs **3,9%** (jądro 1); 2.5D: 11,8% vs 2,7%.
  Odsetek losowań, w których GIN wyraźnie zmienia wygląd: 3D 87,6% vs 33,3%; 2.5D 79,6% vs 30,8%.
  Czyli: jądro 3 daje **ok. 2,5× więcej różnorodności**, ale **ok. 4,5× częściej niszczy kamień**.
  2.5D cierpi mniej, bo jądro 3×3 ma 9 wag, a nie 27, i nie miesza warstw w osi z.
* **Na wyniki segmentacji – jeszcze nieznane.** Spodziewany kierunek: zatarty kamień z etykietą
  „kamień” to szum w etykietach (sieć uczy się zaznaczać miejsca bez widocznego sygnału → więcej
  fałszywych alarmów albo słabsza nauka), wzmocniony jeszcze przez człon KL, który wymusza zgodność
  z takim zepsutym widokiem. Z drugiej strony jądro 3 daje odporność na zmianę tekstury (inne filtry
  rekonstrukcji, inny szum). Która siła przeważy – rozstrzygnie **ablacja `--gin-kernels 1 3`**
  porównana z domyślnym Wariantem C (najlepiej na Barlickim z podziałem na wielkość kamieni:
  efekt powinien być najsilniejszy dla kamieni małych).

#### Druga modyfikacja wynikająca z jądra 1: standaryzacja próbki

Sieć GIN nie ma wyrazu wolnego, więc g(c·x) = c·g(x) dla c > 0. Z jądrem 1 każdy woksel jest
przekształcany niezależnie, a jedyne „załamanie” funkcji jest w zerze. Na obrazach w skali [0, 1]
(wszystkie wartości ≥ 0) załamanie leżało poza zakresem danych, więc GIN zwracał zawsze dokładnie
oryginał albo negatyw (sprawdzone: 100% losowań) – Wariant C był wtedy w praktyce samym IPA.
Art. 15 standaryzował skany do średniej 0 (Sec. IV-A), więc u autorów ten problem nie występował
(a przy jądrze 3 i tak był maskowany przez mieszanie sąsiadów). Teraz GIN standaryzuje każdy patch /
slab przed siecią i wraca do jego skali po – załamanie wypada w średniej jasności patcha (między
tłuszczem a miąższem), co daje 5 typów obrazów z punktu 6.6.

#### Podsumowanie: co zmieniliśmy względem Art. 15 i dlaczego

| Zmiana | Powód | Koszt | Sprawdzenie |
|---|---|---|---|
| Rozmiar jąder GIN: **1** zamiast „małych” (1–3) | kamienie (mediana 4–5 mm, często < 3 mm) są mniejsze niż pole recepcyjne 9 wokseli; jądra 3 zamieniały je w pierścienie / rozmycie | GIN nie zmienia tekstury; wyraźnie zmienia wygląd w ~1/3 losowań zamiast ~85% | 6.5, 6.6, rysunek powyżej; ablacja `--gin-kernels 1 3` |
| **Standaryzacja każdego patcha** przed GIN i powrót do skali po | bez wyrazu wolnego GIN z jądrem 1 na danych ≥ 0 nic nie robi; Art. 15 też podawał dane o średniej 0 | załamanie krzywej zawsze w średniej patcha – tylko 5 typów obrazów | test regresji w `tests/test_augmentations.py`; 6.5 |
| GIN w **3D** (Conv3d) i mapa IPA 3D | Res U-Net uczy się na patchach 3D; Art. 15 jest tylko 2D | – (przy jądrze 1 GIN jest i tak punktowy) | – |
| **2.5D**: jedna sieć GIN na 3 warstwy slabu, wspólna mapa IPA | 3 warstwy to jedno badanie (jedna „akwizycja”); w Art. 15 3 kanały były kopiami jednej warstwy | – | test „ta sama sieć dla wszystkich warstw” |
| **Batch 8** w 2.5D, wspólny dla A, B, C, D | 2 widoki × 16 slabów nie mieszczą się w 8 GB VRAM; wspólna wartość, żeby warianty różniły się tylko augmentacją | odejście od batcha 16 z Art. 2; czas epoki bez zmian | 8 |

Bez zmian (jak w Art. 15): losowe wagi N(0, 1) dla każdego obrazu w każdym kroku, 4 warstwy,
2 kanały ukryte, mieszanie z oryginałem α ~ U(0, 1), normalizacja energii (Eq. 4), mapa IPA z
B-splajnu co 1/4 obrazu i dwa widoki przez zamianę b ↔ 1 − b (Eq. 6), strata
Lseg(T1) + Lseg(T2) + 10·KL (Eq. 3), klasyczne augmentacje włączone razem z GIN/IPA, test na
zwykłych obrazach.

## 7. Wariant D – BucketAugment [Art. 8]

![Wariant D](../figures/aug_variant_D.png)

### 7.1 Algorytm [Sec. II-B, Alg. 1]

1. Na starcie losowanych jest **10 koszyków po 5 operacji** [Sec. III] z puli 10 operacji
   [Sec. II-B-1]. Każda operacja w koszyku ma **stałą siłę** wylosowaną z jednego z 15 równych
   przedziałów zakresu z Tab. I. Operacje są stosowane zawsze (p = 1) [Sec. II-B-1].
2. Losowy koszyk startowy, Q = 0 dla wszystkich, `L_prev = 1000` [Alg. 1, linie 4–6].
3. Trening z bieżącym koszykiem. **Co K epok walidacja** (K = `--val-every`) [Alg. 1, linia 8]:
   * `L_new > L_prev` → `Q[c] −= 1` i **przejście do następnego koszyka** w kolejności;
   * w przeciwnym razie `Q[c] += 1` i koszyk zostaje [linie 9–13];
   * `L_prev = L_new`.
4. `L` = strata walidacyjna Dice + CE liczona na **pełnych ROI** `val` (to samo okno przesuwne
   co przy Dice). CE uśredniona po wszystkich wokselach, Dice kamienia sumowany po wszystkich
   ROI (jak `batch_dice` w treningu). Liczona dla każdego wariantu, kolumna `val_loss`.
5. Stan (koszyki, tablica Q, historia nagród) zapisuje się co walidację do
   `bucket_augment.json` i do checkpointu (wznawianie `--resume` go odtwarza). W `history.csv`:
   `aug_bucket`, `aug_reward`.

Uwaga: w Art. 8 tablica Q jest zapisem oceny koszyków, a wybór koszyka to deterministyczne
„przełącz na następny, gdy strata walidacyjna wzrosła”; implementacja odwzorowuje to dokładnie.

### 7.2 Operacje (Tab. I) i nasza interpretacja parametrów

Tab. I podaje tylko zakresy (min–maks). Nazwy i wielkości odpowiadają parametrom MONAI
(Art. 8 używa SegResNet z MONAI), więc tak je interpretujemy [własna interpretacja].
Wymiar 3D: operacje we wszystkich osiach; 2.5D: w płaszczyźnie.

| Operacja | Tab. I | Jak działa u nas |
|---|---|---|
| identity | – | brak zmiany (zajmuje miejsce w koszyku) |
| translation | 0–10 | przesunięcie ~ U(−m, m) wokseli w każdej osi |
| elastic | 50–150 | jak MONAI `RandElastic`: wygładzony (σ = 7 [własne]) szum × m |
| zoom | 1–2 | powiększenie ~ U(1, m) |
| rotation | 0–0,52 rad | kąt ~ U(−m, m) wokół każdej osi (do 30°) |
| intensity | 0,1–1 | przesunięcie intensywności ~ U(−m, m) |
| contrast | 1–5 | gamma ~ U(1, m) (jak MONAI `AdjustContrast`) |
| sharpening | 10–30 | jak MONAI **`RandGaussianSharpen`** (decyzja D14, 7.4): `b1 = G(x, σ1); b2 = G(b1, 0,5); b1 + m · (b1 − b2)`, σ1 ~ U(0,5; 1) osobno w każdej osi, m = α koszyka |
| smoothing | 0,1–2 (**u nas 0,1–1**, 7.4) | filtr Gaussa σ = m wokseli |
| gaussian_noise | 0,1–0,3 (**u nas 0,01–0,05**, 7.4) | szum N(0, m) |

Operacje przestrzenne koszyka są składane w jedno próbkowanie, potem intensywnościowe w kolejności
z koszyka [własne]. Kontrola znikających kamieni (punkt 3.5) działa także tutaj.

### 7.3 Uwagi do decyzji (F7 w `problemy_trening.md`)

Zakresy z Tab. I wzięte **dosłownie** dają na naszych danych bardzo silne zmiany (widać na rysunku):

* **gaussian_noise 0,1–0,3** – σ = 0,3 to ≈ 360 HU; kamień praktycznie znika w szumie.
  Art. 8 normalizował do [0, 1] pełny zakres HU każdego badania, więc u nich ta sama liczba
  znaczyła coś innego.
* **intensity ±1** – cały obraz wychodzi poza okno wyświetlania (czarny kafelek), ale dla sieci
  z InstanceNorm stałe przesunięcie jest prawie bez znaczenia (normalizacja je usuwa).
* **contrast 5** – obraz bardzo ciemny, zostaje tylko kamień.
* **sharpening** – w pierwszej wersji (σ1 = 3, MONAI `GaussianSharpen`) w praktyce **rozmywał** obraz; od
  2026-12-15 jest `RandGaussianSharpen` (σ1 0,5–1) – patrz 7.4.
* **elastic 150 w 2D** – pole przesunięć MONAI w 2D jest silniejsze niż w 3D (falujące brzegi).

Do zmniejszenia addytywnych operacji (intensity, gaussian_noise) służy
`--bucket-intensity-scale` (np. 0,1). Domyślnie 1,0 = wierne Tab. I.

---

### 7.4 Dostosowanie Wariantu D do małych obiektów (decyzje 2026-12-15)

**Zastosowane w kodzie (stan domyślny Wariantu D):**

1. **Złagodzone zakresy dwóch operacji** (profil `small_objects`): szum 0,01–0,05 zamiast 0,1–0,3, wygładzanie
   σ 0,1–1 zamiast 0,1–2. Pozostałe 8 operacji – zakresy dosłownie z Tab. I. Dosłowne Tab. I:
   `--bucket-ranges art8` (ablacja).
2. **Sharpening jako MONAI `RandGaussianSharpen`** (σ1 ~ U(0,5; 1) w każdej osi, σ2 = 0,5, α = siła koszyka
   10–30) zamiast `GaussianSharpen` (σ1 = 3, σ2 = 1). To zmiana **interpretacji** (Tab. I nie podaje σ), nie
   zakresu – obowiązuje w obu profilach.
3. **Jeden zestaw koszyków** (ziarno 42) na razie; inne zestawy / ziarna – ewentualnie w ablacjach (D16).
4. **Przełączanie koszyków wiernie według Alg. 1** (następny koszyk po pogorszeniu `val_loss`); lepszy
   wybór w duchu Q-learningu – do przemyślenia (D15).

**Efekt na koszykach ziarna 42** (odsetek losowań, w których kamień traci > 75% kontrastu; średnio po
10 koszykach / najgorszy koszyk):

| Wersja | 3D | 2.5D |
|---|---:|---:|
| pierwsza implementacja: Tab. I + `GaussianSharpen` σ1 = 3 | 19,0% / 37% | 7,5% / 18% |
| Tab. I + `RandGaussianSharpen` (`--bucket-ranges art8`) | 7,1% / 31% | 1,7% / 6% |
| **domyślnie: złagodzone + `RandGaussianSharpen`** | **0,1% / 0%** | **0,6% / 3%** |

Dla porównania Wariant C (GIN z jądrem 1): 3,9% (3D) / 2,7% (2.5D).

#### Szczegóły pomiaru i uzasadnienie

**Pomiar** (`scripts/measure_gin_contrast.py` – ta sama miara: odsetek losowań, w których kamień traci > 75%
kontrastu; 30 próbek z kamieniem, Chinese train; każda operacja przy maksymalnej sile z Tab. I):

| Operacja (maks. Tab. I) | 3D | 2.5D | Decyzja |
|---|---:|---:|---|
| gaussian_noise 0,3 (≈ 360 HU) | **82%** | 8% | złagodzone do **0,01–0,05** (12–60 HU; 0,05 → 1% / 1%). Rzeczywisty szum w nerce ≈ 18 HU (0,015) |
| smoothing σ = 2 | **20%** | 17% | złagodzone do **σ 0,1–1** (σ = 1 → 0% / 0%) |
| sharpening α = 30 (σ1 = 3, σ2 = 1) | **17%** | 10% | **`RandGaussianSharpen`** (σ1 0,5–1, σ2 0,5): α = 30 → 0% / 0% (D14) |
| rotation 0,52 rad (30°) | 0% | 0% | bez zmian |
| contrast γ = 5 | 2% | 3% | bez zmian |
| elastic 150, zoom 2, translation 10, intensity 1 | 0% | 0% | bez zmian (intensity: stałe przesunięcie i tak usuwa InstanceNorm) |

Zasada: zmieniamy **tylko operacje, które zmierzalnie zacierają kamień**; reszta zostaje jak w Tab. I.
Profil `small_objects` jest domyślny; dosłowne Tab. I – `--bucket-ranges art8` (ablacja). Liczba operacji,
15 progów i p = 1 bez zmian.

**Skutek na koszykach ziarna 42** (odsetek losowań z zatartym kamieniem, średnio po 10 koszykach):

| Profil | 3D | 2.5D |
|---|---:|---:|
| Tab. I dosłownie (`art8`) | 19,0% | 7,5% |
| złagodzone (`small_objects`, domyślne) | 11,7% | 6,3% |
| złagodzone + sharpening jak MONAI `RandGaussianSharpen` (σ1 ≈ 0,75, σ2 = 0,5) – **podgląd D14** | **0,0%** | **0,5%** |

**Interpretacja „sharpening” (D14 – zastosowane: `RandGaussianSharpen`).** Tab. I podaje dla sharpeningu α 10–30 – to dokładnie domyślny
zakres α w MONAI `RandGaussianSharpen` (kod źródłowy MONAI, gałąź dev: `sigma1_x=(0.5, 1.0)`, `sigma2_x=0.5`,
`alpha=(10.0, 30.0)`). Wersja deterministyczna `GaussianSharpen` ma `sigma1=3.0, sigma2=1.0, alpha=30.0`.
Formuła obu: `b1 = G(x, σ1); b2 = G(b1, σ2); wynik = b1 + α·(b1 − b2)`. Pierwsza wersja kodu używała σ1 = 3
(wersja deterministyczna), co przy kamieniach ~5 wokseli najpierw je rozmywało. Zakres α z Tab. I wskazuje raczej na
wersję losową z σ1 ∈ [0,5; 1] – bardziej prawdopodobna interpretacja artykułu i zarazem nieszkodliwa dla
kamieni. Inne zakresy Tab. I też są zbliżone do domyślnych MONAI (RandGaussianNoise `std=0.1`,
RandGaussianSmooth `sigma=(0.25, 1.5)`, RandAdjustContrast `gamma=(0.5, 4.5)`), co wspiera hipotezę, że
autorzy użyli transformacji MONAI z wartościami domyślnymi. To wniosek pośredni – artykuł nie wymienia MONAI.
Odrzucone alternatywy: klasyczna maska wyostrzająca na oryginale (wymagałaby przeliczenia α z Tab. I – własna
interpretacja), usunięcie operacji (odejście od 10 operacji Art. 8), pozostawienie σ1 = 3 (zaciera kamienie).

**Do opisu w pracy:** zakresy szumu i wygładzania odbiegają od Art. 8 – uzasadnienie: kamienie (mediana
4–5 mm) są wielokrotnie mniejsze niż nerki i wątroba z Art. 8; dosłowne zakresy zacierały je w 82% (szum) i
20% (wygładzanie) losowań 3D. Sharpening to doprecyzowanie interpretacji, zgodne z zakresem α z Tab. I.

## 8. Wydajność (RTX 5070 Laptop, 8 GB, AMP)

| Model | Wariant | Augmentacja / batch | Krok treningu | Szczyt pamięci GPU |
|---|---|---:|---:|---:|
| 3D, batch 2 | A | – | 188 ms | 1,84 GB |
| | B | 8 ms | 189 ms | 1,86 GB |
| | C | 22 ms | 367 ms | 3,55 GB |
| | D | 13 ms | 191 ms | 1,88 GB |
| 2.5D, batch 16 (pomiar wstępny) | A | – | 470 ms | 4,39 GB |
| | B | 10 ms | 474 ms | 4,40 GB |
| | C (batch 16) | 12 ms | 14,9 s | 8,57 GB – nie mieści się |
| | C (**batch 8**) | – | ok. 0,5 s | jak A przy batchu 16 |
| **2.5D, batch 8 (domyślnie dla wszystkich)** | A | – | 238 ms (epoka 6,3 min vs 6,2 min przy batchu 16) | ok. połowa |
| | D | 34 ms | 472 ms | 4,30 GB |

Walidacja liczy teraz dodatkowo stratę (`val_loss`), co dodaje kilka sekund na epokę.
Wariant C podwaja koszt przejścia sieci [Art. 15 Sec. V: ok. 2× dłużej, 2,5× pamięci].

---

## 9. Zmiany w kodzie

| Plik | Zmiana |
|---|---|
| `src/training/augmentations.py` | **nowy**: `ClassicAugmenter` (B), `GIN`, `pseudo_correlation_map`, `GinIpaAugmenter` (C), `BucketAugmenter` + `apply_bucket_ops` (D), wspólne funkcje przestrzenne i intensywności |
| `src/training/trainer.py` | warianty B/C/D w `VARIANTS`; augmentacja na GPU w `_train_step`; dla C strata Lseg(T1) + Lseg(T2) + 10·KL (**poprawki P1, P2**) zamiast starego mechanizmu `image_view2`; `val_loss` w walidacji; aktualizacja koszyków D po walidacji; stan D w checkpoincie; batch 8 dla C w 2.5D |
| `src/training/inference.py` | `roi_loss_terms`, `validation_loss`; `evaluate_model(..., with_loss=True)` (**F4**) |
| `scripts/train.py` | opcje augmentacji |
| `scripts/visualize_augmentations.py` | **nowy**: 5 rysunków w `figures/` (w tym `aug_gin_jadro_1_vs_3.png`; + zachowana stara wersja rysunku C) |
| `scripts/measure_gin_contrast.py` | **nowy**: pomiar kontrastu kamienia po GIN+IPA dla różnych jąder (punkt 6.5) |
| `tests/test_augmentations.py` | **nowy**: 16 testów (w tym test regresji: GIN z jądrem 1 nie może zwracać ±x) (kształty, binarna maska, powtarzalność, norma Frobeniusa po GIN, zakres i gładkość mapy IPA, komplementarność T1/T2, algorytm Q z Art. 8, małe kamienie nie znikają, trening B/C/D dla obu modeli) |
| `tests/test_models_and_metrics.py` | test nieznanego wariantu używa teraz „Z” (B jest już zarejestrowany) |
