# 11 Autotest

Provádět s prázdným papírem, bez nahlížení. U každého kola je uvedeno, kde je odpověď.

---

## Kolo 1: vzorce zpaměti

Odpovědi: [08-vzorce-minimum.md](08-vzorce-minimum.md)

Napsat, ke každému jednu větu významu:

1. Sigmoida.
2. Log-loss.
3. Entropie $I_H(m)$.
4. Gini impurita $I_G(m)$, obě podoby.
5. Informační zisk $IG(D_p, f, \nu_f)$.
6. TPR, TNR, FPR, ACC, PPV, prevalence.
7. F1, oba tvary.
8. Standardizace.

**Hodnocení:** osm z osmi je nutné minimum. Kterýkoli chybějící znamená vrátit se k příslušnému souboru, ne se ho učit nazpaměť z tohoto seznamu.

---

## Kolo 2: výpočty na číslech

Odpovědi: [09-cisla.md](09-cisla.md)

1. Z matice záměn TN = 295, FP = 105, FN = 130, TP = 126 spočítat ACC, PPV, TPR, TNR, FPR a F1.
2. Spočítat Gini a entropii v kořeni z poměru 1598 nepitných ku 1022 pitným.
3. Spočítat informační zisk dělení `Sulfate <= 258,97` z hodnot: kořen 2620 vzorků a Gini 0,4758, levá větev 70 vzorků a Gini 0,3820, pravá 2550 vzorků a Gini 0,4714.
4. Spočítat váhy tříd `balanced` z $n = 2620$, $n_0 = 1598$, $n_1 = 1022$.
5. Spočítat PPV z Bayese: $TPR = 0{,}492$, $FPR = 0{,}263$, prevalence 0,390. Ověřit shodu s bodem 1.
6. Spočítat, kolik fitů by měl grid search nad mřížkou 4 · 5 · 4 · 4 · 3 · 2 při pěti foldech.
7. Spočítat $\sigma(-0{,}4477)$ a říct, čemu se to číslo rovná.

**Očekávané výsledky:** 0,642 / 0,545 / 0,492 / 0,738 / 0,263 / 0,517; 0,4758 a 0,9648; 0,0068; 0,820 a 1,282; 0,545; 9600; 0,390 což je podíl pitných vzorků.

---

## Kolo 3: výklad bez opory

Odpovědi: [03-metody-koncept.md](03-metody-koncept.md), [05](05-matematika-logisticka-regrese.md), [06](06-matematika-strom-a-les.md), [07](07-validace-a-tuning.md)

Vysvětlit nahlas, souvisle, bez koukání:

1. Celý průběh logistické regrese od vstupu po predikci, včetně toho, proč zrovna sigmoida.
2. Jak roste rozhodovací strom a co znamená, že je stavba hladová.
3. Proč náhodný les losuje featury. Odvodit ze vzorce pro rozptyl průměru korelovaných odhadů.
4. Proč má tentýž model AUC 0,548 a zároveň F1 0,000.
5. Proč je CV skóre 0,559 vyšší než testovací 0,517.
6. Kde přesně by v práci mohl vzniknout data leakage a co mu brání.
7. Rozdíl mezi baggingem a boostingem.
8. Tři členy rozkladu chyby a který z nich je zde dominantní.
9. Doložit slabý signál třemi nezávislými způsoby.

---

## Kolo 4: obhajoba rozhodnutí

Odpovědi: [02-postup-a-rozhodnuti.md](02-postup-a-rozhodnuti.md), [10-otazky.md](10-otazky.md)

Ke každému rozhodnutí říct tři věci: **důvod, zamítnutou alternativu, číslo, které to podpírá.**

| Rozhodnutí | Kontrola |
|---|---|
| imputace místo `dropna()` | zaznělo číslo 38,61 %? |
| medián místo průměru | zaznělo, že rozdíl průměru a mediánu je do 5,19 %? |
| `StandardScaler` místo `RobustScaler` | zaznělo, že šikmost je do 0,62? |
| ponechání odlehlých hodnot | zaznělo 9,92 % a fyzikální platnost? |
| žádné PCA | zaznělo, že max. korelace mezi featurami je 0,17? |
| dva modely plus podlaha | zaznělo, že jde o lineární a nelineární přístup? |
| F1 jako hlavní metrika | zaznělo, že podlaha má accuracy 0,610 a F1 nula? |
| `RandomizedSearchCV` místo mřížky | zaznělo 150 fitů proti 9600? |
| práh 0,5 | zaznělo, že při 0,44 klesne accuracy pod podlahu? |
| split před vším ostatním | zaznělo slovo leakage a role `Pipeline`? |

---

## Kolo 5: simulace zkoušky

Odpovědět nahlas a plynule, jako by u tabule, na těchto pět otázek za sebou. Časový limit dvě minuty na otázku.

1. Popište svou práci: úloha, data, postup, výsledek.
2. Napište entropii a Giniho index a vysvětlete rozdíl.
3. Váš model má accuracy 0,64. Není to málo?
4. Napište log-loss a vysvětlete, proč zrovna tenhle tvar.
5. Kde ve vaší práci hrozil data leakage?

**Kontrola u otázky 1:** odpověď má obsahovat typ úlohy, počet vzorků a featur, poměr tříd, pořadí kroků (split, pipeline, CV, tuning, test), název finálního modelu, F1 a accuracy na testu, srovnání s podlahou a příčinu slabého výsledku.

---

## Poslední kontrola den před zkouškou

- [ ] Osm vzorců ze skupiny A napsáno bez chyby.
- [ ] Deset čísel ze závěru souboru 09 padne okamžitě.
- [ ] Umím nakreslit matici záměn v orientaci z materiálů a doplnit čísla.
- [ ] Umím u tabule spočítat informační zisk nejlepšího dělení.
- [ ] Umím vysvětlit, proč les losuje featury, se vzorcem pro rozptyl.
- [ ] Umím doložit slabý signál třemi způsoby.
- [ ] Vím, že `max_features='sqrt'` a `'log2'` dávají pro 9 featur totéž.
- [ ] Vím, že $\sigma(-0{,}4477) = 0{,}390$ je podíl pitných vzorků.
- [ ] Umím přiznat, že model není v praxi použitelný, a říct proč.
