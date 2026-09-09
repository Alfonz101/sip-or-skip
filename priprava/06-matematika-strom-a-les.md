# 06 Matematika: rozhodovací strom a náhodný les

Úroveň 3. Notace přesně podle sheetu 5.

## Co si z celého souboru odnést

Rozhodovací strom postupně dělí data podle prahů na featurách tak, aby vzniklé skupiny byly co nejčistší (jedna třída). „Čistotu" měří **impurita**. Strom je hladový a sám o sobě kolísá. **Náhodný les** je průměr mnoha záměrně odlišných stromů: kolísání zmizí, schopnost zachytit strukturu zůstane.

Zpaměti (soubor 08): entropie $I_H$, Gini $I_G$, informační zisk $IG$.

**Spolužák výslovně varuje: kdo použije Random Forest, musí umět entropii.** Je to nejpravděpodobnější vzorec k psaní na papír z celé práce.

Vysvětlit slovy: proč jsou v $IG$ váhy, proč les losuje featury, co je out-of-bag.

Klíčové číslo práce: informační zisk nejlepšího dělení je jen 0,0068, tedy asi 1 % informace v kořeni. Nejpřímější důkaz slabého signálu.

## Značení

| Symbol | Význam |
|---|---|
| $m$ | množina vzorků v uzlu |
| $c$ | počet tříd (zde 2) |
| $p(i\mid m)$ | četnost třídy $i$ v množině $m$ |
| $p$ | zkratka pro $p(1\mid m)$, podíl pitných v uzlu |
| $D_p$ | rodičovský uzel |
| $D_{p,L}$, $D_{p,R}$ | levý a pravý potomek |
| $\#D$ | počet prvků množiny $D$ |
| $f$ | featura, podle které se dělí |
| $\nu_f$ | prahová hodnota dělení |
| $B$ | počet stromů v lese |
| $d$ | počet featur (zde 9) |

---

## 1. Impurita (nečistota)

Strom se staví přidáváním dělících pravidel tak, aby nové množiny byly co nejvíc stejnorodé, tedy aby v nich převažovala jedna třída. Míra nestejnorodosti se nazývá **impurita**. Nulová impurita znamená jen jednu třídu v uzlu, maximální znamená rozdělení půl na půl.

Materiály uvádějí tři míry.

### Entropie

**[ZPAMĚTI]** (soubor 08 vzorec A3)

$$I_H(m) = -\sum_{i=1}^{c} p(i|m)\log_2\big(p(i|m)\big)$$

- **Proč minus:** pravděpodobnosti jsou nejvýše 1, jejich logaritmus je tedy záporný. Minus dělá entropii kladnou.
- **Konvence:** pro $p(i|m) = 0$ se bere $p\log_2 p = 0$, protože limitně $p\log_2 p \to 0$.
- **Maximum:** při rovnoměrném zastoupení tříd. Pro dvě třídy 1 bit.
- **Minimum:** nula u stejnorodé množiny.
- **Jednotka:** bit. Entropie je střední množství informace potřebné k určení třídy náhodně vybraného vzorku z uzlu.

Pro dvě třídy s $p = p(1|m)$:

$$I_H(m) = -p\log_2 p - (1-p)\log_2(1-p)$$

### Gini impurita

**[ZPAMĚTI]** (soubor 08 vzorec A4)

$$I_G(m) = 1 - \sum_{i=1}^{c} p(i|m)^2 = \sum_{i=1}^{c} p(i|m)\big(1 - p(i|m)\big)$$

Obě podoby jsou **totožné**, protože $\sum_i p(i|m) = 1$. Na to se dobře ptá. Rozepsáno pro dvě třídy: $1 - p^2 - (1-p)^2 = 2p - 2p^2 = 2p(1-p)$.

- **Maximum:** 0,5 pro dvě třídy, při rovnoměrném zastoupení.
- **Minimum:** nula u stejnorodé množiny.
- **Význam:** pravděpodobnost, že náhodně vybraný vzorek bude chybně zařazen, pokud by se mu třída přiřadila losováním podle rozdělení v uzlu.

### Chyba klasifikace

$$I_E(m) = 1 - \max_{i=1,\dots,c} p(i|m)$$

Materiály ji uvádějí a hned upozorňují na problém: **nemá v maximu derivaci**, což může vadit při numerické optimalizaci. Proto se v praxi nepoužívá.

### Srovnání

| | Entropie $I_H$ | Gini $I_G$ | Chyba $I_E$ |
|---|---|---|---|
| maximum pro 2 třídy | 1 | 0,5 | 0,5 |
| minimum | 0 | 0 | 0 |
| výpočet | logaritmus, pomalejší | násobení, rychlejší | maximum |
| hladkost v maximu | ano | ano | **ne** |
| ve scikit-learn | `criterion='entropy'` | `criterion='gini'`, výchozí | není |

> **[JEN KDYŽ SE PTAJÍ] Proč entropie a Gini dávají podobné stromy.** Pro přirozený logaritmus platí aproximace $-\ln p \approx 1-p$, takže $-\sum_i p_i\ln p_i \approx \sum_i p_i(1-p_i) = I_G(m)$. Gini je aproximací entropie prvního řádu. Obě jsou konkávní funkce s maximem uprostřed a nulou v krajích, proto vedou k velmi podobným dělením.

---

## 2. Informační zisk

O kolik dané dělení sníží impuritu. Strom v každém uzlu vybere dělení, které informační zisk **maximalizuje**.

Rodičovský uzel $D_p$ se dělí podmínkou na featuře $f$ s hodnotou $\nu_f$ na potomky $D_{p,L}$ a $D_{p,R}$.

**[ZPAMĚTI]** (soubor 08 vzorec A5)

$$IG(D_p, f, \nu_f) = I(D_p) - \frac{\#D_{p,L}}{\#D_p}I(D_{p,L}) - \frac{\#D_{p,R}}{\#D_p}I(D_{p,R})$$

kde $I(\cdot)$ je zvolená míra impurity (entropie nebo Gini).

**Proč jsou tam ty zlomky:** jsou to váhy podle počtu prvků v potomcích. Bez nich by algoritmus preferoval dělení, které odřízne jediný čistý vzorek (impurita takového potomka je nula), přestože zbytek dat zůstane stejně nesourodý. Nejčastější chyba u zkoušky: zapomenuté vážení.

**Platí $IG \geq 0$**, dělení tedy nikdy impuritu nezvýší.

> **[JEN KDYŽ SE PTAJÍ]** $IG \geq 0$ plyne z konkávnosti impurity a Jensenovy nerovnosti.

---

## 3. Algoritmus stavby

Postup podle materiálů odpovídá **ID3**, který je určený pro diskrétní hodnoty. Pro spojité featury, což je náš případ, se používá **CART**:

1. Pro každou featuru $f$ seřaď její hodnoty a jako kandidátní prahy $\nu_f$ vezmi středy mezi sousedními odlišnými hodnotami.
2. Pro každou dvojici $(f, \nu_f)$ spočítej $IG$ dělení $x_f \leq \nu_f$.
3. Vyber dvojici s největším $IG$, rozděl uzel.
4. Rekurzivně opakuj v obou větvích, dokud neplatí zastavovací podmínka.
5. V listu ulož podíly tříd, ty slouží jako predikovaná pravděpodobnost.

**Hladovost.** V každém uzlu se rozhoduje lokálně, bez ohledu na dopad o dvě úrovně níž. Není to zaručeně nejlepší strom, ale nalezení globálně optimálního stromu je výpočetně neproveditelné, takže hladový postup je praktický kompromis.

---

## 4. Přeučení a prořezávání

Pokud se hloubka neomezí, mohou vzniknout velmi hluboké stromy, kde listy obsahují jednoprvkové množiny. Strom se pak chová jako **paměť na trénovací data**: na tréninku klasifikuje výborně a na testu výrazně hůř.

Dvě obrany:

- **Pre-pruning:** omezení růstu předem (maximální hloubka, minimální počet vzorků). Princip Occamovy břitvy.
- **Post-pruning:** strom se nechá vyrůst a pak se větve odstraňují zpětně.

Použité parametry a jejich vyladěné hodnoty:

| Parametr | Význam | Výchozí | Vyladěno |
|---|---|---|---|
| `max_depth` | maximální hloubka | `None` | `None` |
| `min_samples_split` | minimum vzorků pro dělení uzlu | 2 | 2 |
| `min_samples_leaf` | minimum vzorků v listu | 1 | **8** |

**Není `min_samples_leaf=8` s neomezenou hloubkou protimluv?** Není. Neomezená hloubka dovolí stromu jít hluboko tam, kde jsou data hustá, minimální velikost listu zaručí, že žádný list nestojí na jednom nebo dvou vzorcích. Naměřeno: stromy se zastavily samy v průměrné hloubce 21,3 se 155 listy.

---

## 5. Výpočet na datech z této práce

Tohle je nejlepší věc, kterou lze u tabule předvést. Trénovací sada: 2620 vzorků, 1598 nepitných a 1022 pitných, tedy $p = 1022/2620 = 0{,}3901$.

**Impurita kořene:**

$$I_G = 2\cdot 0{,}3901\cdot 0{,}6099 = 0{,}4758$$

$$I_H = -0{,}3901\log_2 0{,}3901 - 0{,}6099\log_2 0{,}6099 = 0{,}5299 + 0{,}4350 = 0{,}9648 \text{ bitu}$$

Entropie je blízko maximu 1, protože poměr 61 : 39 není daleko od rovnoměrného.

**Nejlepší jediné dělení v celých datech** je `Sulfate <= 258,97`:

| Uzel | $\#D$ | $p$ | $I_G$ |
|---|---|---|---|
| kořen $D_p$ | 2620 | 0,3901 | 0,4758 |
| levý $D_{p,L}$ | 70 | 0,7429 | 0,3820 |
| pravý $D_{p,R}$ | 2550 | 0,3804 | 0,4714 |

$$IG = 0{,}4758 - \frac{70}{2620}\cdot 0{,}3820 - \frac{2550}{2620}\cdot 0{,}4714 = 0{,}4758 - 0{,}0102 - 0{,}4588 = 0{,}0068$$

Při kritériu entropie vyjde totéž dělení se ziskem 0,0102 bitu z 0,9648, tedy zhruba **1 % informace**.

**Interpretace:** nejsilnější jednotlivé pravidlo, které v datech existuje, odděluje kapsu 70 vzorků a jinak nechá poměr tříd skoro beze změny. Strom o hloubce 1 by dosáhl accuracy 0,623 proti podlaze 0,610. Je to nejpřímější důkaz slabého signálu, jaký lze předvést.

---

## 6. Bagging

Náhodný les je soubor stromů. Aby se stromy lišily, každý se učí na jiné verzi dat.

Materiály (sheet 5) popisují bagging jako rozdělení datasetu $D$ na podmnožiny $D_i$, na každé se naučí jeden klasifikátor, výsledek vzniká většinovým hlasováním, a klasifikátory se učí nezávisle, tedy klidně paralelně.

**Přesnější technický popis, který se hodí doplnit:** podmnožiny $D_i$ vznikají **losováním s vracením** ze souboru velikosti $n$, přičemž se losuje také $n$ vzorků. Odtud název bootstrap.

### Kolik vzorků strom nevidí

**[POCHOPIT]** (soubor 08 vzorec B4)

Pravděpodobnost, že konkrétní vzorek nebude v jednom losování vybrán, je $1 - \frac{1}{n}$. Při $n$ nezávislých losováních:

$$P(\text{vzorek mimo}) = \left(1-\frac{1}{n}\right)^{n} \xrightarrow[n\to\infty]{} e^{-1} \approx 0{,}368$$

Každý strom tedy vidí zhruba **63,2 % unikátních vzorků** a 36,8 % zůstává **out-of-bag**.

### Out-of-bag odhad

Pro každý vzorek se predikce udělá jen ze stromů, které ho v tréninku neměly. Vznikne odhad chyby na neznámých datech bez oddělené validační sady.

Naměřeno: `oob_score_` = 0,651 proti testovací accuracy 0,642. Blízkost obou čísel potvrzuje, že model nepřeučuje nad rámec očekávání.

---

## 7. Proč průměrování snižuje rozptyl

Jádro celého náhodného lesa.

**Pro $B$ nezávislých odhadů** se stejným rozptylem $\sigma^2$:

$$\mathrm{Var}\left(\frac{1}{B}\sum_{b=1}^{B}\hat f_b\right) = \frac{\sigma^2}{B}$$

Rozptyl klesá lineárně s počtem modelů. Kdyby to platilo, stačilo by přidávat stromy donekonečna.

**Jenže stromy nezávislé nejsou.** Učí se na překrývajících se datech. Pro identicky rozdělené odhady s párovou korelací $\rho$ platí:

**[POCHOPIT, nejcennější vzorec o lese]** (soubor 08 vzorec B5)

$$\mathrm{Var}\left(\frac{1}{B}\sum_{b=1}^{B}\hat f_b\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$$

**Co z toho plyne:** druhý člen jde s rostoucím $B$ k nule, ale **první člen $\rho\sigma^2$ zůstává**. Přidávání stromů tedy naráží na strop daný korelací mezi stromy. Jediný způsob, jak jít níž, je snížit samotné $\rho$. **A přesně k tomu slouží náhodný výběr featur.** Tohle je odpověď na otázku „proč les losuje featury".

> **[JEN KDYŽ SE PTAJÍ] Odvození.** $\frac{1}{B^2}\big(B\sigma^2 + B(B-1)\rho\sigma^2\big) = \frac{\sigma^2}{B} + \frac{B-1}{B}\rho\sigma^2$, což je po úpravě totéž.

---

## 8. Náhodný výběr featur

Při každém dělení se uvažuje jen náhodná podmnožina $m$ z $d$ featur. Materiály na to odkazují parametrem `max_features`.

$$m = \lfloor\sqrt{d}\rfloor \ (\texttt{sqrt}), \qquad m = \lfloor\log_2 d\rfloor \ (\texttt{log2}), \qquad m = d \ (\texttt{None})$$

Pro $d = 9$: $\lfloor\sqrt{9}\rfloor = 3$ a $\lfloor\log_2 9\rfloor = \lfloor 3{,}17\rfloor = 3$.

**Obě nastavení jsou tedy zde totožná.** Tuning vybral `max_features='log2'`, což znamená přesně totéž jako `'sqrt'`. Dobrý postřeh k diskusi: tuning mezi nimi rozlišit nemohl.

**Kompromis:** menší $m$ znamená slabší jednotlivé stromy (vyšší zkreslení), zato menší korelaci mezi nimi (nižší $\rho$). Právě rovnováha mezi těmito dvěma efekty je to, co se ladí.

---

## 9. Predikce lesa

Scikit-learn **průměruje pravděpodobnosti**, ne hlasy:

$$\hat p(x) = \frac{1}{B}\sum_{b=1}^{B}\hat p_b(x), \qquad \hat y = \mathbb{1}\big[\hat p(x) \geq 0{,}5\big]$$

kde $\hat p_b(x)$ je podíl třídy 1 v listu, do kterého vzorek ve stromu $b$ propadl.

Materiály mluví o většinovém hlasování, což je popis obecného principu baggingu. U vyvážených stromů dají obě varianty podobný výsledek, ale nejsou totožné.

**Důsledek pro tuto práci:** průměr 400 čísel z intervalu [0,1], navíc z listů s nejméně 8 vzorky, vyhladí extrémy. Naměřený rozsah predikcí je proto jen 0,20 až 0,87.

---

## 10. Důležitost featur

$$\mathrm{Imp}(f) = \frac{1}{B}\sum_{b=1}^{B}\ \sum_{\text{uzly dělící podle } f} \frac{\#D_p}{n}\cdot IG(D_p, f, \nu_f)$$

následně normováno tak, aby součet přes všechny featury byl 1.

Slovy: **sečti přes všechny stromy a všechny uzly, které dělí podle dané featury, vážený informační zisk.** Anglicky mean decrease in impurity, MDI.

**Známé zkreslení:** metoda nadhodnocuje featury s mnoha různými hodnotami (spojité, vysoká kardinalita), protože nabízejí víc kandidátních prahů. Zde jsou všechny featury spojité se srovnatelnou kardinalitou, takže se zkreslení projeví rovnoměrně.

> **[JEN KDYŽ SE PTAJÍ]** Nezkreslená alternativa je **permutační důležitost**: hodnoty jedné featury se náhodně přeházejí a měří se, o kolik klesne skóre na validačních datech.

**Naměřeno:** hodnoty leží mezi 0,154 (`ph`) a 0,081 (`Organic_carbon`), zatímco rovnoměrné rozdělení při devíti featurách je $1/9 = 0{,}111$. Poměr nejsilnější ku nejslabší je 1,9. U datasetu se skutečným signálem bývá tento poměr v řádu desítek.

---

## 11. Shrnutí lesa do jedné věty

Jeden hluboký strom má nízké zkreslení a vysoký rozptyl. Průměr mnoha **záměrně dekorelovaných** takových stromů si nízké zkreslení ponechá a rozptyl srazí až na $\rho\sigma^2$.

---

## Kontrolní otázky k tomuto souboru

1. Napište entropii, vysvětlete znaménko a konvenci pro $p = 0$.
2. Napište Gini v obou podobách a ukažte, proč jsou totožné.
3. Proč se nepoužívá impurita založená na chybě klasifikace?
4. Napište informační zisk a vysvětlete, proč jsou tam váhy.
5. Spočítejte entropii a Gini v kořeni z poměru 1598 : 1022.
6. Spočítejte informační zisk dělení `Sulfate <= 258,97`.
7. Odvoďte, kolik procent vzorků zůstává out-of-bag.
8. Napište rozptyl průměru korelovaných odhadů a vysvětlete, proč z něj plyne losování featur.
9. Kolik featur zvažuje les při dělení v této práci a proč jsou `sqrt` a `log2` totožné?

Pokračování: [07-validace-a-tuning.md](07-validace-a-tuning.md)
