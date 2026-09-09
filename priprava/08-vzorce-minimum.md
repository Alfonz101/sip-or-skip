# 08 Vzorce: minimum k zapamatování

Tento soubor je **jediný, ze kterého se učí zpaměti**. Všechno ostatní stačí umět vysvětlit slovy.

## Co si z celého souboru odnést

Existuje **osm vzorců** (skupina A), které se musí umět napsat na papír bez nahlédnutí, vždy s jednou větou o tom, co znamenají. Vzorec bez výkladu je k ničemu. Vedle nich je šest vzorců (skupina B), které stačí umět vysvětlit slovy, a hrstka dalších (skupina C), u kterých stačí vědět, že existují.

Značky v souborech 04 až 07 na tento soubor odkazují:

| Značka v souborech 04 až 07 | Odpovídá zde |
|---|---|
| `[ZPAMĚTI]` | skupina A, psát na papír |
| `[POCHOPIT]` | skupina B, vysvětlit slovy |
| `[JEN KDYŽ SE PTAJÍ]` | skupina C nebo mimo, jen povědomí |

Doporučený nácvik: skupinu A přepsat na papír několikrát za sebou, vždy s větou významu. Postup s papírem je na konci souboru.

---

## Skupina A: osm vzorců zpaměti

### A1. Sigmoida

$$\sigma(z) = \frac{1}{1+e^{-z}}$$

**Věta k tomu:** převede libovolné reálné skóre do intervalu (0,1), takže z něj vznikne pravděpodobnost. Nula se zobrazí na 0,5.

**Kde v práci:** logistická regrese, převod lineárního skóre na pravděpodobnost pitnosti.

---

### A2. Log-loss (ztrátová funkce logistické regrese)

$$J = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i\ln\hat p_i + (1-y_i)\ln(1-\hat p_i)\Big]$$

**Věta k tomu:** měří, jak špatně model předpovídá. Je to záporný logaritmus věrohodnosti. Pro $y=1$ zbyde $-\ln\hat p$, tedy nula při jisté správné predikci a nekonečno při jisté chybné. Minimalizuje se místo maximalizace věrohodnosti, protože logaritmus je rostoucí a součet se snáz derivuje než součin.

**Kde v práci:** to, co logistická regrese uvnitř minimalizuje.

**Nejčastější chyba:** vynechané minus. Bez něj se funkce maximalizuje místo minimalizace.

---

### A3. Entropie

$$I_H(m) = -\sum_{i=1}^{c} p(i|m)\log_2\big(p(i|m)\big)$$

**Věta k tomu:** střední množství informace v bitech potřebné k určení třídy náhodně vybraného vzorku z uzlu $m$. Maximální při rovnoměrném zastoupení tříd (pro dvě třídy 1 bit), nulová u stejnorodé množiny. Minus je tam proto, že logaritmus čísla pod jedničkou je záporný.

**Kde v práci:** míra nečistoty při stavbě stromů náhodného lesa, volitelné kritérium `criterion='entropy'`.

**Toto je nejpravděpodobnější vzorec k psaní na papír z celé práce.**

---

### A4. Gini impurita

$$I_G(m) = 1 - \sum_{i=1}^{c} p(i|m)^2 = \sum_{i=1}^{c} p(i|m)\big(1-p(i|m)\big)$$

**Věta k tomu:** pravděpodobnost chybného zařazení, pokud by se třída losovala podle rozdělení v uzlu. Obě podoby jsou totožné, protože součet četností je 1. Pro dvě třídy vychází $2p(1-p)$ s maximem 0,5.

**Kde v práci:** výchozí kritérium dělení v `RandomForestClassifier`.

---

### A5. Informační zisk

$$IG(D_p, f, \nu_f) = I(D_p) - \frac{\#D_{p,L}}{\#D_p}I(D_{p,L}) - \frac{\#D_{p,R}}{\#D_p}I(D_{p,R})$$

**Věta k tomu:** o kolik dělení sníží nečistotu. Zlomky jsou váhy podle počtu prvků v potomcích, bez nich by algoritmus preferoval odříznutí jediného čistého vzorku. Strom vybírá dělení, které $IG$ maximalizuje.

**Kde v práci:** kritérium výběru dělení v každém uzlu každého stromu.

**Nejčastější chyba:** zapomenuté vážení. Bez něj vzorec přestává platit.

---

### A6. Metriky z matice záměn

$$TPR = \frac{TP}{P} = \frac{TP}{TP+FN} \qquad TNR = \frac{TN}{N} = \frac{TN}{TN+FP} \qquad FPR = \frac{FP}{N} = 1 - TNR$$

$$ACC = \frac{TP+TN}{P+N} \qquad PPV = \frac{TP}{TP+FP} \qquad Prevalence = \frac{P}{P+N}$$

**Věta k tomu:** TPR (recall) říká, kolik ze skutečně pozitivních model našel. PPV (precision) říká, kolik z označených pozitivních je skutečně pozitivních. TNR říká totéž pro negativní třídu.

**Kde v práci:** vyhodnocení všech modelů. Čísla: TP = 126, TN = 295, FP = 105, FN = 130.

---

### A7. F1 skóre

$$F_1 = 2\cdot\frac{PPV\cdot TPR}{PPV + TPR} = \frac{2\,TP}{2\,TP + FP + FN}$$

**Věta k tomu:** harmonický průměr precision a recall. Je tažen dolů menší z obou složek, a pokud je jedna nulová, je nulový celý. Proto odhalí model, který menšinovou třídu ignoruje, což accuracy neudělá.

**Kde v práci:** hlavní metrika, podle ní se ladily hyperparametry.

**Nejčastější chyba:** zapomenutá dvojka v čitateli.

---

### A8. Standardizace (z-score)

$$z_i = \frac{x_i - \mu_i}{\sigma_i}$$

**Věta k tomu:** převede sloupec na nulový průměr a jednotkový rozptyl. Parametry $\mu$ a $\sigma$ se počítají **výhradně z trénovací sady**, jinak vzniká data leakage.

**Kde v práci:** druhý krok pipeline, kvůli logistické regresi, jejíž koeficienty a regularizace závisejí na měřítku featur.

---

## Skupina B: šest vzorců k vysvětlení, ne k psaní

Tyhle stačí umět vyslovit a vysvětlit. Pokud si je člověk vybaví i zapsat, tím lépe.

### B1. Derivace sigmoidy

$$\sigma'(z) = \sigma(z)\big(1-\sigma(z)\big)$$

Maximální v nule (0,25), na okrajích jde k nule. Model tedy skoro nereaguje na vzorky, které už klasifikuje jistě.

### B2. Gradient log-lossu

$$\frac{\partial J}{\partial w_j} = \frac{1}{n}\sum_{i=1}^{n}\big(\hat p_i - y_i\big)x_{ij}$$

Vážený průměr featur, kde vahou je chyba predikce. Správně a jistě klasifikované vzorky do gradientu skoro nepřispívají.

**Pozor na znaménko:** při minimalizaci ztráty je pořadí $\hat p - y$, ne obráceně.

### B3. Váhy tříd

$$w_k = \frac{n}{K\cdot n_k}$$

Zde $w_0 = 0{,}820$ a $w_1 = 1{,}282$, poměr 1,564. Efekt odpovídá posunu rozhodovacího prahu na prevalenci, tedy na 0,390.

### B4. Podíl out-of-bag vzorků

$$\left(1-\frac{1}{n}\right)^{n} \longrightarrow e^{-1} \approx 0{,}368$$

Každý strom nevidí zhruba 37 % vzorků, což umožňuje odhad chyby zdarma. Zde `oob_score_` = 0,651.

### B5. Rozptyl průměru korelovaných odhadů

$$\mathrm{Var}\left(\frac{1}{B}\sum_b \hat f_b\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$$

**Nejcennější myšlenka o náhodném lese.** Druhý člen jde s počtem stromů k nule, první ne. Přidávání stromů proto naráží na strop daný korelací mezi nimi, a jediná cesta níž je snížit $\rho$. K tomu slouží náhodný výběr featur při každém dělení.

### B6. AUC slovně

$$AUC = P\big(\hat p(x^{+}) > \hat p(x^{-})\big)$$

Pravděpodobnost, že náhodný pozitivní vzorek dostane vyšší skóre než náhodný negativní. Nezávisí na prahu ani na prevalenci. Hodnota 0,5 je náhoda, pod 0,5 znamená obrácené seřazení.

---

## Skupina C: co se neučit

Tyto vzorce jsou v přípravě zmíněné pro úplnost, ale u zkoušky se nečekají. Stačí vědět, že existují, a umět jednou větou říct, k čemu jsou.

| Vzorec | Stačí vědět |
|---|---|
| Hesián logistické regrese $H = \frac{1}{n}X^TSX$ | je pozitivně semidefinitní, úloha je konvexní, minimum je jediné |
| $F_\beta$ | zobecnění F1, $\beta>1$ váží víc recall |
| PPV z prevalence přes Bayese | precision závisí na složení populace, TPR a FPR ne |
| rozklad chyby na bias a varianci | tři členy: zkreslení, rozptyl, neredukovatelný šum |
| $P = 1-(1-q)^n$ u random search | 30 losování trefí nejlepších 5 % prostoru s pravděpodobností 0,785 |
| šikmost, kovariance, Brierovo skóre | pomocné statistiky, v práci jen jako čísla |
| MDI důležitost featur | součet váženého poklesu impurity přes uzly dělící podle dané featury |

---

## Nácvik: co dělat s papírem

**Kolo 1.** Napsat A1 až A8 popořadě, ke každému jednu větu významu. Zkontrolovat.

**Kolo 2.** Napsat je v náhodném pořadí, bez nahlížení.

**Kolo 3.** Ke každému vzorci ze skupiny A dosadit čísla z práce:

| Vzorec | Dosazení |
|---|---|
| A1 | $\sigma(-0{,}4477) = 0{,}390$, což je podíl pitných vzorků |
| A3 | $I_H = 0{,}9648$ bitu v kořeni z poměru 1598 : 1022 |
| A4 | $I_G = 2\cdot 0{,}3901\cdot 0{,}6099 = 0{,}4758$ |
| A5 | $IG = 0{,}4758 - \frac{70}{2620}0{,}3820 - \frac{2550}{2620}0{,}4714 = 0{,}0068$ |
| A6 | $TPR = \frac{126}{256} = 0{,}492$, $PPV = \frac{126}{231} = 0{,}545$, $ACC = \frac{421}{656} = 0{,}642$ |
| A7 | $F_1 = \frac{252}{487} = 0{,}517$ |

**Kolo 4.** Vysvětlit B1 až B6 nahlas, bez psaní.

---

## Seznam nejčastějších chyb, souhrnně

- Chybějící minus u log-lossu.
- Obrácené znaménko v gradientu ($y - \hat p$ místo $\hat p - y$).
- Chybějící dvojka v čitateli F1.
- Chybějící vážení v informačním zisku.
- Tvrzení, že $1-\sum p^2$ a $\sum p(1-p)$ jsou různé věci. Jsou totožné.
- Vynechání členu $\rho\sigma^2$ u rozptylu průměru, čímž zmizí důvod, proč les losuje featury.
- Záměna precision a recall. Precision má ve jmenovateli predikce (TP+FP), recall skutečnost (TP+FN).

Pokračování: [09-cisla.md](09-cisla.md)
