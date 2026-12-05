# ICZMP – instrukcja rysowania masek kamieni (34 ROI)

Krok 6 z `PLAN.md`. Źródła: `NOTATKI ICZMP.txt` (twój przegląd), opisy z
`info.txt` (`descriptions.md`), oznaczone slice'y (`stones_slices` + notatki)
i automatycznie znalezione jasne obiekty w nerce (próg 180 HU, rdzeń ≥ 250 HU).

## Uruchomienie

```powershell
.venv\Scripts\python scripts\mask_editor.py --root datasets\iczmp\preprocessed_roi --split all --sort patient
.venv\Scripts\python scripts\mask_editor.py --root datasets\iczmp\preprocessed_roi --split all --patient Pac3 --side R
.venv\Scripts\python scripts\mask_editor.py --root datasets\iczmp\preprocessed_roi --summary
```

- Ostrzeżenie edytora o zbiorze `test` – ignorować (ICZMP to cały zbiór testowy).
- Współrzędne poniżej są w układzie edytora: suwak **Z** (0 = dół ROI, od stóp)
  oraz **Y, X** – pasek stanu napari pokazuje `[Z, Y, X]` pod kursorem.
- „Szukaj w z …” = zakres slice'ów, na których wg oznaczeń jest kamień. Zakres
  mówi tylko o wysokości, nie o stronie – dlatego bywa wpisany w obie nerki.
- Statusy: **Ctrl+S** zapis (`edited`), **Shift+A** OK bez zmian (`approved`,
  dla pustych nerek), **Shift+F** `flagged` + notatka (wątpliwe), **N/P**
  następne/poprzednie ROI, **W** okna CT, **Shift+klik** Smart Seed (włączyć
  checkbox) – dobry na małe złogi, **Ctrl+Z** cofnij.

## Zasady

1. Zaznaczaj **każdy kamień widoczny w ROI**, także kamień moczowodu, który
   mieści się w ramce (Pac13, Pac15, Pac18) – model widzi całe ROI, więc
   niezaznaczony kamień liczyłby się jako fałszywy alarm modelu.
2. Kamieni **poza** ROI (moczowody niżej, pęcherz) nie da się tu zaznaczyć –
   to krok 4 (odłożony).
3. Nerka bez kamienia → **Shift+A** (pusta maska `approved`). To ważne ROI
   negatywne – sprawdzić całą nerkę, nie tylko zakres z.
4. Nie zaznaczaj: zwapnień naczyń, flebolitów, kości, kontrastu w UKM.
5. Wątpliwość → zaznacz, jak uważasz, i **Shift+F** z notatką.
6. Małe kamienie (2–3 mm) mają po przeskalowaniu tylko ~200–400 HU – okno
   „stone” i Smart Seed z progiem ~150–200 HU.

## Lista ROI

Legenda: ✅ = zaznaczyć kamień, ⬜ = nerka bez kamienia (Shift+A),
⚠️ = przypadek specjalny. „Kandydat” = obiekt znaleziony automatycznie.

### Pac2 – kamienie tylko w moczowodzie (poza ROI)
- **L** ⬜ pusta. Opis: „uwapnionych złogów w UKM nerek nie uwidoczniono”.
- **R** ⬜ pusta.

### Pac3 – kamień w prawej nerce (scalony z Pac1)
- **R** ✅ 1 kamień. Szukaj w z 21–35. **Kandydat: Z 32, X 73, Y 80** (344 HU).
- **L** ⬜⚠️ pusta – złóg, który wg ciebie nie jest kamieniem → **trudny
  negatyw**: Shift+F z notatką „złóg, nie kamień – hard negative” (albo
  Shift+A, jeśli wolisz bez flagi).

### Pac4 – kamień tylko w moczowodzie (poza ROI)
- **L** ⬜ pusta. **R** ⬜ pusta. Opis: nerki bez zmian ogniskowych.

### Pac5 – ⚠️ HARD EXAMPLE (kontrast, dziecko, masa grzybicza w miedniczce P)
- **R** ✅⚠️ Opis: masa 21×20×37 mm w UKM NP z **dwoma brzeżnymi zwapnieniami
  dł. 5 mm**; reszta jasnego to kontrast. **Do decyzji przed rysowaniem**:
  proponuję zaznaczyć tylko te dwa zwapnienia, kontrastu i samej masy nie.
  Kandydaci (część to kontrast!): Z 24–29 X 51 Y 61 (994 HU),
  Z 38–47 X 37 Y 56 (727 HU), Z 47–52 X 37 Y 51, Z 51–56 X 57 Y 55.
  Na koniec Shift+F z notatką, co zaznaczono.
- **L** ⬜⚠️ wg opisu bez zmian; jasny obiekt poza nerką (Z 39–71, X 65, Y 24)
  to raczej kontrast/jelito – nie zaznaczać. Shift+A.

### Pac6 – kamienie tylko w moczowodzie (poza ROI)
- **L** ⬜ pusta (opis: UKM NL bez złogów). **R** ⬜ pusta (zastój, kamień niżej
  w moczowodzie).

### Pac7 – kamień w prawej nerce + 2 w moczowodzie (poza ROI) (scalony z Pac17)
- **R** ✅ 1 kamień, 2,5 mm, część środkowa nerki. Szukaj w z 51–60 (bardzo
  mały – brak kandydata automatycznego, Smart Seed).
- **L** ⬜ pusta (opis: nerka lewa bez złogów).

### Pac8 – kamień w lewej nerce + 2 w moczowodach (poza ROI)
- **L** ✅ 1 kamień, ~2 mm, kielich grupy środkowej. Szukaj w z 43–52 (mały,
  brak kandydata).
- **R** ⬜ pusta (zastój po prawej, kamień w dystalnym moczowodzie – poza ROI).

### Pac10 – ⚠️ krzywy pacjent; 2 kamienie w lewej, 1 w prawej
- **L** ✅ 2 kamienie. Szukaj w z 41–59. **Kandydaci: Z 51–55, X 97, Y 47**
  (551 HU, w nerce) oraz **Z 44–49, X 91–92, Y 50–54** (408–427 HU, tuż przy
  nerce – miedniczka?).
- **R** ✅ 1 kamień – **ręczne ROI, bez maski nerki**. **Kandydat: Z 84–92,
  X 87, Y 81** (1539 HU, wyraźny). Zakres z 22–55 (dolna część ramki) to
  okolica talerza biodrowego i jelit – sprawdzić, ale jasne struktury tam to
  najpewniej kość; nie zaznaczać, jeśli to kość. Obiekt Z 72–75 X 81 Y 91
  (1085 HU) – sprawdzić, co to jest.

### Pac11 – kamień w lewej nerce
- **L** ✅ 1 kamień 7×3 mm, kielich górny. **Kandydat: Z 61–63, X 52, Y 40**
  (1173 HU).
- **R** ⬜ pusta (zakres z 65–72 to ten sam poziom co kamień po lewej).

### Pac12 – odłożony (brak ROI)

### Pac13 – kamień w prawym moczowodzie, mieści się w ROI
- **R** ✅ 1 kamień 6×3 mm w moczowodzie ok. 30 mm od miedniczki, poniżej
  dolnego bieguna, przyśrodkowo. Szukaj w z 16–30 (poza nerką – kandydat nie
  szukał poza nerką). Widoczny zastój UKM P.
- **L** ⬜ pusta.

### Pac14 – kamień w prawej nerce (zaakceptowany; scalony z Pac9)
- **R** ✅ 1 kamień. Szukaj w z 27–34. **Kandydat: Z 30, X 61, Y 76** (383 HU,
  mały).
- **L** ⬜ pusta (zakres z 17–24 – sprawdzić, oczekiwana pusta).

### Pac15 – kamień w prawym moczowodzie, mieści się w ROI
- **R** ✅ 1 kamień. Szukaj w z 33–42, poza nerką (moczowód).
- **L** ⬜ pusta.

### Pac16 – kamień przy ujściu moczowodu do pęcherza (poza ROI)
- **L** ⬜ pusta. **R** ⬜ pusta (poszerzony UKM P, bez kamienia w nerce).

### Pac18 – kamień w lewej nerce + kamienie moczowodów mieszczące się w ROI
- **L** ✅ Szukaj w z 20–23 (notatka „958–966 – lewa nerka”) i z 66–71
  (notatka 1147–1165). **Kandydat: Z 68–69, X 68, Y 58** (291 HU).
- **R** ✅? Sprawdzić z 20–23 i z 66–71 – wg notatek kamienie moczowodów
  „łapią się” do ROI; jeśli kamień po prawej – zaznaczyć, jeśli nie – Shift+A.

### Pac19 – kamień w lewej nerce
- **L** ✅ 1 kamień (2–3 mm). Szukaj w z 67–74. **Kandydat: Z 70–71, X 86,
  Y 57** (421 HU).
- **R** ⬜ pusta (z 81–88 to ten sam poziom). Opis mówi o drobnych złogach
  obustronnie – jeśli zobaczysz złóg po prawej, zaznacz.

### Pac20 – 2 kamienie w lewej, 1 w prawej (brak kandydatów – małe)
- **L** ✅ 2 kamienie. Szukaj w z 36–41, 54–58, 68–73.
- **R** ✅ 1 kamień. Szukaj w z 54–59, 72–76, 86–91.

### Pac21 – 2 kamienie w prawej, 1 w lewej (drobne, 2–3 mm)
- **L** ✅ 1 kamień (kielich dolny, 3 mm). Szukaj w z 26–30, 33–38, 51–55.
  **Kandydat: Z 35–36, X 60, Y 69** (533 HU).
- **R** ✅ 2 kamienie (kielich górny i dolny, ≤ 2 mm). Szukaj w z 45–49,
  52–57, 70–74. **Kandydat: Z 47–48, X 58, Y 60** (478 HU); drugiego szukaj
  w pozostałych zakresach.

## Podsumowanie oczekiwań

| | ROI |
|---|---|
| z kamieniem (✅) | Pac3 R, Pac5 R⚠️, Pac7 R, Pac8 L, Pac10 L, Pac10 R, Pac11 L, Pac13 R, Pac14 R, Pac15 R, Pac18 L, (Pac18 R?), Pac19 L, Pac20 L, Pac20 R, Pac21 L, Pac21 R – **16–17** |
| puste (⬜) | Pac2 L/R, Pac3 L (hard negative), Pac4 L/R, Pac5 L, Pac6 L/R, Pac7 L, Pac8 R, Pac11 R, Pac13 L, Pac14 L, Pac15 L, Pac16 L/R, Pac19 R – **17–18** |

Po skończeniu: `mask_editor.py --summary` – wszystkie 34 ROI powinny mieć
status `approved` / `edited` / `flagged`.
