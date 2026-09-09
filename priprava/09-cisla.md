# 09 Čísla z práce

Referenční přehled. Všechny hodnoty pocházejí z výstupů notebooku, dopočítané hodnoty jsou označené.

**Čísla, která musí sedět bez přemýšlení, jsou zvýrazněná tučně.**

---

## Data

| Veličina | Hodnota |
|---|---|
| řádků celkem | **3276** |
| featur | **9**, všechny `float64` |
| nepitných / pitných | 1998 / 1278 |
| poměr tříd | **60,99 % / 39,01 %** |
| duplicitní řádky | 0 |
| záporné hodnoty | 0 |
| pH mimo rozsah 0 až 14 | 0 |

## Chybějící hodnoty

| Veličina | Hodnota |
|---|---|
| celkem chybí | 1434 |
| `Sulfate` | 781 |
| `ph` | 491 |
| `Trihalomethanes` | 162 |
| řádků s alespoň jedním NaN | **1265, tedy 38,61 %** |
| po `dropna()` by zbylo | 2011 řádků |
| největší rozdíl v míře chybění mezi třídami | **1,87 procentního bodu** |

## Popisná statistika

| Veličina | Hodnota |
|---|---|
| rozsah směrodatných odchylek | 0,78 (`Turbidity`) až 8768,6 (`Solids`) |
| max. absolutní šikmost | 0,62 (`Solids`), ostatní pod 0,27 |
| max. rozdíl průměru a mediánu | 5,19 % |
| odlehlých hodnot podle 1,5 · IQR | 366 |
| řádků s alespoň jednou odlehlou | 325, tedy 9,92 % |
| nejvíc odlehlých | `Hardness`, 83, tedy 2,53 % naměřených hodnot sloupce |
| max. korelace mezi dvojicí featur | **0,17** (`Solids` a `Sulfate`), ostatní pod 0,11 |
| max. korelace featury s cílem | **0,034** (`Solids`) |
| rozsah `Solids` | 321 až 61 227 ppm, IQR 15 667 až 27 333 |
| extrémní pH | 4 vzorky pod 1,0, 4 nad 13,0 |

## Split a příprava

| Veličina | Hodnota |
|---|---|
| trénink / test | **2620 / 656** |
| pitných v tréninku / testu | 1022 / 256 |
| nepitných v tréninku / testu | 1598 / 400 |
| podíl pitných | 39,01 % / 39,02 % |
| rozdíl mediánů train a celek | `ph` 0,0017, `Trihalomethanes` 0,0568, `Sulfate` 0 |
| průměry testu po standardizaci | −0,106 až 0,076 |
| odchylky testu po standardizaci | 0,949 až 1,037 |
| chybějící hodnoty po zpracování | 0 |

---

## Cross-validace na trénovací sadě

Pětinásobná stratifikovaná, 524 vzorků na fold.

| Model | F1 | ACC | PPV | TPR | ROC-AUC |
|---|---|---|---|---|---|
| Většinová třída | 0,000 | **0,610** | 0,000 | 0,000 | 0,500 |
| Logistická regrese | **0,000** | 0,610 | 0,000 | 0,000 | **0,477** |
| Náhodný les (výchozí) | 0,453 | 0,672 | 0,648 | 0,349 | |
| Náhodný les po tuningu | **0,559** | 0,661 | 0,566 | 0,553 | |

Přínos tuningu: **+0,106 v F1** (z 0,453 na 0,559).

---

## Testovací sada

| Model | F1 | ACC | PPV | TPR | ROC-AUC | fit | predikce |
|---|---|---|---|---|---|---|---|
| Většinová třída | 0,000 | 0,610 | 0,000 | 0,000 | 0,500 | | |
| Logistická regrese | 0,000 | 0,610 | 0,000 | 0,000 | 0,548 | 0,005 s | 1 ms |
| Náhodný les po tuningu | **0,517** | **0,642** | 0,545 | 0,492 | 0,660 | 1,7 s | 36 ms |

**Matice záměn vyladěného lesa:** TN = **295**, FP = **105**, FN = **130**, TP = **126**.

Chybných predikcí: 235 z 656, tedy 35,8 %.

Přínos nad podlahou: **3,2 procentního bodu accuracy**.

Rozdíl CV a testu: 0,559 − 0,517 = **0,042**.

---

## Vyladěný model

| Veličina | Hodnota |
|---|---|
| `n_estimators` | **400** |
| `max_depth` | `None` |
| `min_samples_split` | 2 |
| `min_samples_leaf` | **8** |
| `max_features` | `'log2'`, což je pro 9 featur totéž jako `'sqrt'`, tedy 3 |
| `class_weight` | **`'balanced'`** |
| CV F1 nejlepší kombinace | 0,559 |
| počet losovaných kombinací | 30 |
| počet fitů | 150 |
| doba hledání | zhruba 30 s |
| velikost úplné mřížky | 1920 kombinací, 9600 fitů |

## Vnitřek lesa

| Veličina | Hodnota |
|---|---|
| out-of-bag accuracy | 0,651 |
| průměrná hloubka stromu | 21,3 (min 14, max 42) |
| průměrný počet listů | 155 |
| váhy tříd | 0,820 a 1,282, poměr 1,564 |
| rozsah predikovaných pravděpodobností | **0,20 až 0,87** |
| vzorků v pásmu 0,4 až 0,6 | **379, chybovost 42,7 %** |
| vzorků mimo pásmo | 277, chybovost 26,4 % |

## Důležitost featur

Rovnoměrné rozdělení při devíti featurách je 0,111.

| Featura | Důležitost |
|---|---|
| `ph` | **0,154** |
| ostatní | mezi tím |
| `Organic_carbon` | **0,081** |

Poměr nejsilnější ku nejslabší: 1,9.

## Logistická regrese, naučené parametry

| Veličina | Hodnota |
|---|---|
| největší koeficient | **0,0604** (`Solids`) |
| bias | **−0,4477** |
| $\sigma(\text{bias})$ | **0,390**, což je podíl pitných vzorků |
| max. predikce na testu | **0,4797** |
| max. predikce na tréninku | 0,4776 |
| počet predikcí nad prahem 0,5 | **0** |

Pořadí koeficientů podle absolutní hodnoty: `Solids` 0,0604, `Chloramines` 0,0423, `ph` 0,0290, `Organic_carbon` −0,0289, `Sulfate` −0,0173, `Trihalomethanes` 0,0086, `Conductivity` 0,0058, `Hardness` −0,0038, `Turbidity` 0,0024.

---

## Ručně dopočítané hodnoty

Nejsou v notebooku, slouží k předvedení výpočtu u tabule.

| Veličina | Hodnota |
|---|---|
| $p(1\mid m)$ v kořeni | 0,3901 |
| Gini v kořeni | **0,4758** |
| entropie v kořeni | **0,9648 bitu** |
| nejlepší jediné dělení | **`Sulfate <= 258,97`** |
| levá větev | 70 vzorků, 74,29 % pitných, Gini 0,3820 |
| pravá větev | 2550 vzorků, 38,04 % pitných, Gini 0,4714 |
| informační zisk v Gini | **0,0068** |
| informační zisk v entropii | 0,0102 bitu |
| accuracy stromu o hloubce 1 | 0,623 |

---

## Porušené limity u vzorků označených jako pitné

| Limit | Porušuje | Z naměřených |
|---|---|---|
| TDS do 1000 mg/l | **1277** | **1278** |
| chloraminy do 4 ppm | 1242 | 1278 |
| pH 6,5 až 8,5 | 518 | 1101 |

---

## Ověření stropu mimo notebook

Devět variant, stejná pětinásobná stratifikovaná cross-validace na trénovací sadě. Do odevzdávané práce se nepromítá.

| Varianta | F1 při prahu 0,5 | Nejlepší F1 | Práh |
|---|---|---|---|
| Vyladěný náhodný les (finální model) | 0,560 | 0,593 | 0,44 |
| Vyladěný les s `KNNImputer` | 0,553 | 0,595 | 0,43 |
| Vyladěný les s `IterativeImputer` | 0,558 | 0,590 | 0,43 |
| `HistGradientBoostingClassifier` | 0,475 | 0,591 | 0,20 |
| `HistGradientBoostingClassifier`, `balanced` | 0,520 | 0,592 | 0,24 |
| `ExtraTreesClassifier`, `balanced` | 0,423 | 0,600 | 0,36 |
| `KNeighborsClassifier(n_neighbors=25)` | 0,349 | 0,583 | 0,24 |
| `LogisticRegression`, `balanced` | **0,416** | 0,561 | 0,41 |
| Táž s `PolynomialFeatures(2)` | **0,540** | 0,595 | 0,39 |

**Čtyři závěry k zapamatování:**

1. Sedm rodin modelů se sbíhá k F1 mezi 0,58 a 0,60. Strop tedy neurčuje model.
2. Chytřejší imputace nepomáhá (0,553 a 0,558 proti mediánu 0,560), protože korelace mezi featurami nepřesahují 0,17.
3. Logistická regrese s vahami tříd dosáhne 0,416 místo nuly. Nulové F1 nezpůsobil model, ale výchozí nastavení bez vah.
4. Logistická regrese s polynomiálními featurami dosáhne 0,540, tedy skoro jako les. Rozdíl mezi baseline a lesem způsobuje nelinearita, ne rodina modelu.

**Posun prahu na 0,44:** testovací F1 by vzrostlo z 0,517 na 0,537, ale accuracy by klesla z 0,642 na 0,553 (pod podlahu 0,610) a precision z 0,545 na 0,451.

---

## Deset čísel, která musí padnout okamžitě

| Otázka | Odpověď |
|---|---|
| Kolik vzorků a featur? | 3276 a 9 |
| Poměr tříd? | 61 : 39, přesně 60,99 ku 39,01 |
| Kolik řádků má chybějící hodnotu? | 1265, tedy 38,61 % |
| Referenční podlaha? | accuracy 0,610 |
| Nejlepší model a jeho F1 na testu? | vyladěný náhodný les, 0,517 |
| Jeho accuracy? | 0,642, tedy 3,2 p. b. nad podlahou |
| Matice záměn? | 295, 105, 130, 126 |
| Nejvyšší korelace s cílem? | 0,034 |
| Entropie v kořeni? | 0,9648 bitu |
| Zisk nejlepšího dělení? | 0,0068 |

Pokračování: [10-otazky.md](10-otazky.md)
