# Barlicki – ROI do przejrzenia

Wygenerowano: `python tools\barlicki_roi_review.py`. Przegląd: `python tools\view_roi_barlicki.py --review`.

Kandydaci na złogi: woksele ≥ 150 HU w otoczce wypukłej nerki (na każdym przekroju) poszerzonej o 5 mm, ognisko z maksimum ≥ 200 HU (podgląd kroku 5, nie maska).

- ROI: 397, z kandydatem: 261, bez kandydata: 136
- Pacjenci z kandydatem w co najmniej jednym ROI: 184 / 200
- ROI do przejrzenia: **84** (priorytet 1: 28, 2: 11, 3: 19, 4–5: 26)

Priorytety: 1 – opis mówi o złogu po tej stronie, a nie ma kandydata, albo największe ognisko jest po przeciwnej stronie niż w opisie; 2 – złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie, kandydat na krawędzi ROI, ROI ucięte; 3 – strona „bez kamicy” z kandydatem, niepewny opis; 4 – pacjent szczególny, złóg poza nerką, strona nieznana; 5 – bardzo dużo kandydatów.

| Prio | ROI | Kandydaci | Największy [mm³ / mm / HU] | Excel max [mm] | Powody |
|---:|---|---:|---|---:|---|
| 1 | Kamica_nerkowa_5_R | 0 | – | 2 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_13_R | 2 | 3973.4 / 43.8 / 2006 | 5 | opis: złóg tylko po stronie L, a największe ognisko (3973.4 mm³) jest po tej stronie – pomyłka strony w opisie albo zwapnienie? ; pacjent szczególny: prawa nerka mała z cewnikiem, skolioza |
| 1 | Kamica_nerkowa_15_L | 0 | – | 2 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_17_L | 0 | – | 2 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_22_L | 0 | – | 2 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_47_L | 0 | – | 7 | opis: złóg po tej stronie, brak kandydata ; niepewny opis: możliwy słabo uwapniony złóg 7 mm |
| 1 | Kamica_nerkowa_65_R | 0 | – | 2.5 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_73_R | 0 | – | 6 | opis: złóg po tej stronie, brak kandydata ; opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI |
| 1 | Kamica_nerkowa_76_R | 0 | – | 6 | opis: złóg po tej stronie, brak kandydata ; opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI |
| 1 | Kamica_nerkowa_78_R | 0 | – | 7 | opis: złóg po tej stronie, brak kandydata ; opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI ; złóg poza nerkami: złóg 5x7 mm w środkowej części moczowodu prawego (ok. 10 cm od pęcherza) |
| 1 | Kamica_nerkowa_79_L | 1 | 349.5 / 11.2 / 1532 | 13 | flaga Excela: złóg tylko po stronie R, a największe ognisko (349.5 mm³) jest po tej stronie – pomyłka strony w opisie albo zwapnienie? |
| 1 | Kamica_nerkowa_79_R | 0 | – | 13 | flaga Excela: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_81_L | 0 | – | 6 | flaga Excela: złóg po tej stronie, brak kandydata ; opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI ; złóg poza nerkami: złóg 6x3,5 mm w moczowodzie lewym, 4-5 cm od miedniczki |
| 1 | Kamica_nerkowa_91_R | 22 | 472.5 / 40 / 369 | 13 | flaga Excela: złóg tylko po stronie L, a największe ognisko (472.5 mm³) jest po tej stronie – pomyłka strony w opisie albo zwapnienie? ; ROI ucięte granicą skanu: X ; dużo kandydatów (22) – liczne drobne złogi albo zwapnienia ; pacjent szczególny: nerka P przy brzegu pola skanu (ROI ucięte w X) |
| 1 | Kamica_nerkowa_102_R | 1 | 61.9 / 7.5 / 396 | 3 | opis: złóg tylko po stronie L, a największe ognisko (61.9 mm³) jest po tej stronie – pomyłka strony w opisie albo zwapnienie? |
| 1 | Kamica_nerkowa_115_R | 0 | – | 2 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_125_R | 0 | – | 2 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_128_L | 0 | – | 3 | opis: złóg po tej stronie, brak kandydata ; opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI ; złóg poza nerkami: złóg 6 mm w moczowodzie lewym, ok. 4 cm od pęcherza |
| 1 | Kamica_nerkowa_135_L | 0 | – | 2 | flaga Excela: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_145_L | 0 | – | 3 | flaga Excela: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_148_L | 0 | – | 3 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_155_R | 0 | – | 1.5 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_165_R | 0 | – | 3 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_182_L | 0 | – | 4 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_191_L | 0 | – | 10 | opis: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_196_L | 0 | – | 8 | flaga Excela: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_196_R | 0 | – | 8 | flaga Excela: złóg po tej stronie, brak kandydata |
| 1 | Kamica_nerkowa_206_L | 3 | 139.9 / 11.2 / 1726 | 11 | opis: złóg tylko po stronie R, a największe ognisko (139.9 mm³) jest po tej stronie – pomyłka strony w opisie albo zwapnienie? |
| 2 | Kamica_nerkowa_27_L | 0 | – | 5 | opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI ; niepewny opis: liczne bardzo drobne złogi lub zwapnienia w rzucie piramid |
| 2 | Kamica_nerkowa_27_R | 1 | 27.4 / 6.2 / 356 | 5 | opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI ; niepewny opis: liczne bardzo drobne złogi lub zwapnienia w rzucie piramid |
| 2 | Kamica_nerkowa_29_L | 2 | 5014.7 / 32.2 / 556 | 20 | opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI ; pacjent szczególny: obie nerki powiększone, złogi do 36 mm |
| 2 | Kamica_nerkowa_29_R | 2 | 6484.2 / 33.8 / 618 | 20 | opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI ; pacjent szczególny: obie nerki powiększone, złogi do 36 mm |
| 2 | Kamica_nerkowa_31_R | 4 | 288.3 / 10 / 1351 | 11 | ROI ucięte granicą skanu: Z ; pacjent szczególny: dolne bieguny nerek przy granicy skanu (ROI P ucięte w Z) |
| 2 | Kamica_nerkowa_43_R | 2 | 747.4 / 12.8 / 1649 | 14 | opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI |
| 2 | Kamica_nerkowa_51_R | 2 | 12.7 / 5 / 300 | 11 | opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI ; pacjent szczególny: złóg w moczowodzie prawym (poza ROI) ; złóg poza nerkami: złóg w moczowodzie prawym 7x6x9 mm (poniżej skrzyżowania z naczyniami biodrowymi) |
| 2 | Kamica_nerkowa_56_L | 2 | 6.3 / 2.5 / 253 | 5.2 | opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI |
| 2 | Kamica_nerkowa_92_R | 0 | – | 2 | ROI ucięte granicą skanu: Z ; pacjent szczególny: nerka P blisko granicy skanu w Z |
| 2 | Kamica_nerkowa_144_L | 1 | 240.5 / 10.5 / 1202 | 8 | opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI ; niepewny opis: zwapnienie lub złóg 13x4 mm |
| 2 | Kamica_nerkowa_189_L | 2 | 793.1 / 16.5 / 845 | 21 | opis: złóg w połączeniu miedniczkowo-moczowodowym / moczowodzie – sprawdzić, czy jest w ROI ; pacjent szczególny: prawa nerka usunięta |
| 3 | Kamica_nerkowa_12_L | 1 | 15.5 / 3.8 / 676 | 2 | niepewny opis: złóg lub zwapnienie w naczyniu (3 mm, NL) |
| 3 | Kamica_nerkowa_12_R | 1 | 5.6 / 3 / 218 | 2 | niepewny opis: złóg lub zwapnienie w naczyniu (3 mm, NL) |
| 3 | Kamica_nerkowa_35_L | 10 | 45.7 / 9.8 / 697 | 3.5 | dużo kandydatów (10) – liczne drobne złogi albo zwapnienia ; niepewny opis: złogi i zwapnienia w tej samej nerce |
| 3 | Kamica_nerkowa_35_R | 6 | 255.9 / 21.2 / 1168 | 3.5 | niepewny opis: złogi i zwapnienia w tej samej nerce |
| 3 | Kamica_nerkowa_47_R | 0 | – | 7 | niepewny opis: możliwy słabo uwapniony złóg 7 mm |
| 3 | Kamica_nerkowa_55_L | 1 | 25.3 / 10 / 402 | 1.5 | opis: ta strona bez kamicy, a jest kandydat 25.3 mm³ (402 HU) – zwapnienie? |
| 3 | Kamica_nerkowa_61_L | 2 | 8.4 / 5 / 286 | 7 | niepewny opis: duży złóg z poprzedniego badania obecnie niewidoczny |
| 3 | Kamica_nerkowa_61_R | 3 | 1195.3 / 17.5 / 1698 | 7 | niepewny opis: duży złóg z poprzedniego badania obecnie niewidoczny |
| 3 | Kamica_nerkowa_64_L | 0 | – | 5 | niepewny opis: zwapnienie 5 mm – możliwy złóg |
| 3 | Kamica_nerkowa_64_R | 1 | 43.6 / 6.2 / 601 | 5 | niepewny opis: zwapnienie 5 mm – możliwy złóg |
| 3 | Kamica_nerkowa_109_L | 4 | 62.6 / 6.2 / 760 | 50 | niepewny opis: marskie nerki ze zwapnieniami, złogami i uwapnionymi torbielami ; pacjent szczególny: małe marskie nerki ze zwapnieniami |
| 3 | Kamica_nerkowa_109_R | 4 | 107.6 / 13.5 / 366 | 50 | niepewny opis: marskie nerki ze zwapnieniami, złogami i uwapnionymi torbielami ; pacjent szczególny: małe marskie nerki ze zwapnieniami |
| 3 | Kamica_nerkowa_132_L | 1 | 23.2 / 5 / 388 | 4 | opis: ta strona bez kamicy, a jest kandydat 23.2 mm³ (388 HU) – zwapnienie? |
| 3 | Kamica_nerkowa_144_R | 0 | – | 8 | niepewny opis: zwapnienie lub złóg 13x4 mm |
| 3 | Kamica_nerkowa_152_R | 3 | 45.7 / 10 / 869 | 3 | niepewny opis: drobne słabo uwapnione złogi / zwapnienia do 3 mm ; pacjent szczególny: jedyna nerka prawa |
| 3 | Kamica_nerkowa_163_L | 0 | – | 15 | niepewny opis: obszar nieregularnych zwapnień 15 mm – najprawdopodobniej złogi |
| 3 | Kamica_nerkowa_163_R | 2 | 650.4 / 13.5 / 1563 | 15 | niepewny opis: obszar nieregularnych zwapnień 15 mm – najprawdopodobniej złogi |
| 3 | Kamica_nerkowa_175_L | 1 | 17.6 / 3.8 / 307 | 3 | niepewny opis: zwapnienie / złóg 3 mm |
| 3 | Kamica_nerkowa_175_R | 0 | – | 3 | niepewny opis: zwapnienie / złóg 3 mm |
| 4 | Kamica_nerkowa_11_L | 1 | 56.2 / 8.2 / 650 | 14 | pacjent szczególny: prawa nerka mała (23 ml), zepchnięta |
| 4 | Kamica_nerkowa_11_R | 3 | 1447 / 16.5 / 1472 | 14 | pacjent szczególny: prawa nerka mała (23 ml), zepchnięta |
| 4 | Kamica_nerkowa_13_L | 1 | 25.3 / 6.2 / 543 | 5 | pacjent szczególny: prawa nerka mała z cewnikiem, skolioza |
| 4 | Kamica_nerkowa_31_L | 5 | 440.9 / 14.2 / 1303 | 11 | pacjent szczególny: dolne bieguny nerek przy granicy skanu (ROI P ucięte w Z) |
| 4 | Kamica_nerkowa_34_L | 8 | 778.4 / 13.8 / 1434 | 15 | dużo kandydatów (8) – liczne drobne złogi albo zwapnienia ; pacjent szczególny: lewa nerka mała, marska |
| 4 | Kamica_nerkowa_34_R | 1 | 33.8 / 5.2 / 478 | 15 | pacjent szczególny: lewa nerka mała, marska |
| 4 | Kamica_nerkowa_49_L | 4 | 114074 / 106.2 / 1684 | – | pacjent szczególny: stan po nefrektomii prawej |
| 4 | Kamica_nerkowa_51_L | 1 | 562.5 / 12.5 / 1633 | 11 | pacjent szczególny: złóg w moczowodzie prawym (poza ROI) ; złóg poza nerkami: złóg w moczowodzie prawym 7x6x9 mm (poniżej skrzyżowania z naczyniami biodrowymi) |
| 4 | Kamica_nerkowa_78_L | 0 | – | 7 | złóg poza nerkami: złóg 5x7 mm w środkowej części moczowodu prawego (ok. 10 cm od pęcherza) |
| 4 | Kamica_nerkowa_81_R | 0 | – | 6 | złóg poza nerkami: złóg 6x3,5 mm w moczowodzie lewym, 4-5 cm od miedniczki |
| 4 | Kamica_nerkowa_91_L | 2 | 19 / 9 / 311 | 13 | pacjent szczególny: nerka P przy brzegu pola skanu (ROI ucięte w X) |
| 4 | Kamica_nerkowa_92_L | 1 | 4.2 / 2.5 / 234 | 2 | pacjent szczególny: nerka P blisko granicy skanu w Z |
| 4 | Kamica_nerkowa_119_L | 2 | 68.9 / 10.5 / 1193 | 10 | pacjent szczególny: złóg w pęcherzu (poza ROI) ; złóg poza nerkami: złóg 7x5 mm w skrzepie w pęcherzu moczowym |
| 4 | Kamica_nerkowa_119_R | 4 | 184.2 / 8.2 / 1276 | 10 | pacjent szczególny: złóg w pęcherzu (poza ROI) ; złóg poza nerkami: złóg 7x5 mm w skrzepie w pęcherzu moczowym |
| 4 | Kamica_nerkowa_128_R | 1 | 2.8 / 1.5 / 212 | 3 | złóg poza nerkami: złóg 6 mm w moczowodzie lewym, ok. 4 cm od pęcherza |
| 4 | Kamica_nerkowa_207_L | 4 | 42.2 / 6.2 / 636 | 6 | pacjent szczególny: część ROI L spoza pola skanu |
| 4 | Kamica_nerkowa_207_R | 0 | – | 6 | pacjent szczególny: część ROI L spoza pola skanu |
| 5 | Kamica_nerkowa_9_L | 11 | 1424.5 / 22.5 / 1844 | 12 | dużo kandydatów (11) – liczne drobne złogi albo zwapnienia |
| 5 | Kamica_nerkowa_9_R | 8 | 483.8 / 12.5 / 1694 | 12 | dużo kandydatów (8) – liczne drobne złogi albo zwapnienia |
| 5 | Kamica_nerkowa_67_L | 9 | 3801.1 / 33.8 / 1564 | 9 | dużo kandydatów (9) – liczne drobne złogi albo zwapnienia |
| 5 | Kamica_nerkowa_75_L | 11 | 17.6 / 5.2 / 354 | 4 | dużo kandydatów (11) – liczne drobne złogi albo zwapnienia |
| 5 | Kamica_nerkowa_121_R | 8 | 59.1 / 6.2 / 382 | 5 | dużo kandydatów (8) – liczne drobne złogi albo zwapnienia |
| 5 | Kamica_nerkowa_123_L | 14 | 299.5 / 10.5 / 1461 | 10 | dużo kandydatów (14) – liczne drobne złogi albo zwapnienia |
| 5 | Kamica_nerkowa_123_R | 17 | 199 / 9 / 1187 | 10 | dużo kandydatów (17) – liczne drobne złogi albo zwapnienia |
| 5 | Kamica_nerkowa_157_R | 8 | 45 / 6.2 / 535 | 4 | dużo kandydatów (8) – liczne drobne złogi albo zwapnienia |
| 5 | Kamica_nerkowa_169_R | 8 | 2937 / 26.2 / 1517 | 27 | dużo kandydatów (8) – liczne drobne złogi albo zwapnienia |
