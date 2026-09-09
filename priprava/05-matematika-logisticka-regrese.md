# 05 Matematika: logistická regrese

Úroveň 3. Nejtěžší soubor přípravy. Čte se až po 03 (jak model funguje slovně) a 04 (metriky).

## Co si z celého souboru odnést

Logistická regrese dělá čtyři věci:

1. Spočítá **vážený součet** featur a přičte posun. Vznikne jedno číslo, skóre.
2. Protlačí skóre **sigmoidou**, čímž z něj udělá pravděpodobnost mezi 0 a 1.
3. **Váhy** nastaví tak, aby ta pravděpodobnost co nejlíp seděla na trénovací data. Míra „jak dobře sedí" je **log-loss**.
4. Nová voda je pitná, když je pravděpodobnost aspoň 0,5.

Zpaměti se učí **jen sigmoida a log-loss** (soubor 08, vzorce A1 a A2). Všechno ostatní stačí umět vysvětlit slovy.

## Značení

Stejné jako v materiálech (sheety 2 a 6).

| Symbol | Význam |
|---|---|
| $x$ | jeden vzorek, vektor devíti hodnot featur |
| $X$ | celá matice dat, řádky jsou vzorky, sloupce featury |
| $y$ | skutečné labely, vektor nul a jedniček |
| $y_i$ | label $i$-tého vzorku, 0 (nepitná) nebo 1 (pitná) |
| $w$ | váhy, jedno číslo na featuru, celkem devět |
| $w_j$ | váha $j$-té featury |
| $b$ | posun (bias), jedno číslo |
| $z$ | skóre vzorku, $z = w^T x + b$, libovolné reálné číslo |
| $\hat p$ | odhad modelu, pravděpodobnost že vzorek je pitný, mezi 0 a 1 |
| $\hat y$ | tvrdá predikce po prahování, 0 nebo 1 |
| $\sigma$ | sigmoida, funkce co mění $z$ na $\hat p$ |
| $n$ | počet vzorků |

Stříška nad písmenem (`^`) vždy znamená **odhad modelu**, ne skutečnou hodnotu. Zápis $w^T x$ je jen zkratka pro vážený součet $w_1 x_1 + w_2 x_2 + \dots + w_9 x_9$.

---

## 1. Proč nestačí obyčejná přímka

Materiály začínají tím, že i lineární regresi lze zneužít jako klasifikátor. Model je

$$y \approx X\cdot w + b$$

váhy se hledají metodou nejmenších čtverců, tedy minimalizací součtu čtvercových odchylek $\min_w \|y - Xw\|^2$, a klasifikace vznikne prahováním $\hat y > 0{,}5$.

Tento přístup má dva problémy, kvůli kterým se používá logistická regrese:

1. **Výstup nedává smysl jako pravděpodobnost.** $x\cdot w + b$ může vyjít −3 nebo 7. Pravděpodobnost musí být mezi 0 a 1.
2. **Čtvercová ztráta trestá i správné predikce.** Vzorek, který je jasně pitný a model mu dá hodnotu 3, je klasifikovaný správně a s velkou rezervou. Čtvercová ztráta ho přesto pokutuje za to, že to není přesně 1.

Logistická regrese oba problémy řeší: sigmoida stlačí výstup do intervalu (0, 1) a log-loss netrestá jistotu ve správném směru.

> **[JEN KDYŽ SE PTAJÍ] Normální rovnice.** U lineární regrese vede podmínka minima na $X^T X w = X^T y$, což je soustava s uzavřeným řešením. U logistické regrese analogická podmínka uzavřené řešení nemá (viz sekce 5).

---

## 2. Sigmoida

**[ZPAMĚTI]**

$$\sigma(z) = \frac{1}{1+e^{-z}}$$

Význam symbolů:

| Symbol | Význam |
|---|---|
| $\sigma$ | název funkce (řecké malé sigma), nikoli proměnná |
| $z$ | vstup, jedno reálné číslo z $(-\infty, +\infty)$, v modelu skóre $z = w^Tx + b$ |
| $e$ | Eulerovo číslo, $e \approx 2{,}718$, základ přirozeného logaritmu |
| $e^{-z}$ | mocnina; pro velké kladné $z$ blízká nule, pro velké záporné $z$ velmi velká |
| $\sigma(z)$ | výstup, číslo v $(0, 1)$, interpretovaný jako $\hat p$ |

### Vlastnosti, které je nutné umět vyjmenovat

| Vlastnost | Hodnota |
|---|---|
| obor hodnot | $(0, 1)$, tedy vždy platná pravděpodobnost |
| $\sigma(0)$ | $0{,}5$ |
| $z \to +\infty$ | $\sigma \to 1$ |
| $z \to -\infty$ | $\sigma \to 0$ |
| symetrie | $\sigma(-z) = 1 - \sigma(z)$ |
| tvar | rostoucí esovitá křivka, nejstrmější v nule |

Obor hodnot plyne přímo ze vzorce: $e^{-z}$ je vždy kladné, jmenovatel $1+e^{-z}$ je tedy vždy větší než 1 a konečný, a zlomek proto leží mezi 0 a 1. Krajní hodnoty vzniknou dosazením:

- $z = 0$: $e^{0} = 1$, takže $\sigma(0) = \tfrac{1}{1+1} = 0{,}5$
- $z \to +\infty$: $e^{-z} \to 0$, takže $\sigma \to \tfrac{1}{1+0} = 1$
- $z \to -\infty$: $e^{-z} \to +\infty$, takže $\sigma \to \tfrac{1}{\infty} = 0$

### Symetrie

Vztah $\sigma(-z) = 1 - \sigma(z)$ se ověří rozšířením zlomku faktorem $e^{-z}$:

$$\sigma(-z) = \frac{1}{1+e^{z}} = \frac{e^{-z}}{1+e^{-z}} = 1 - \frac{1}{1+e^{-z}} = 1 - \sigma(z)$$

Geometricky jde o bodovou souměrnost grafu podle bodu $(0,\ 0{,}5)$. Opačné skóre vede na doplňkovou pravděpodobnost: skóre $+2$ dá třeba 0,88, skóre $-2$ dá 0,12.

### Derivace

**[POCHOPIT]** (psát zpaměti se nemusí, viz soubor 08 vzorec B1)

$$\sigma'(z) = \sigma(z)\big(1-\sigma(z)\big)$$

$\sigma'(z)$ udává strmost křivky, tedy o kolik se změní výstup, když se vstup nepatrně změní.

Odvození, kdyby padl dotaz: $\sigma(z) = (1+e^{-z})^{-1}$, podle pravidla o derivaci složené funkce (vnější mocnina $(\cdot)^{-1}$, vnitřek $1+e^{-z}$ s derivací $-e^{-z}$)

$$\sigma'(z) = -(1+e^{-z})^{-2}\cdot(-e^{-z}) = \frac{e^{-z}}{(1+e^{-z})^2} = \frac{1}{1+e^{-z}}\cdot\frac{e^{-z}}{1+e^{-z}} = \sigma(z)\big(1-\sigma(z)\big)$$

Druhý činitel je $1-\sigma(z)$ podle vztahu symetrie výše. Zapsáno přes $p = \sigma(z)$ je derivace $p(1-p)$, s **maximem 0,25 v bodě $p = 0{,}5$** a limitou 0 na obou koncích.

**Význam:** model se skoro neučí ze vzorků, které už klasifikuje velmi jistě (tam je $\sigma' \approx 0$), a soustředí se na vzorky u hranice. Totéž se objeví u gradientu log-lossu v sekci 5, kde je člen $\hat p_i - y_i$ malý právě u jistých správných predikcí.

---

## 3. Model

Skóre vzorku a jeho převod na pravděpodobnost:

$$z = w^T x + b, \qquad \hat p = \sigma(z) = \frac{1}{1+e^{-(w^T x + b)}}$$

Materiály používají zkrácený zápis $\hat y = \frac{1}{1+e^{-w\cdot x}}$, kde je posun schovaný do rozšířené matice $X = (\overline{1}, X)$ s prvním sloupcem samých jedniček. Váha u toho sloupce je pak $b$.

### Proč zrovna sigmoida a ne jiná esovitá funkce

**[POCHOPIT]**

Není to libovolná volba. Model stojí na předpokladu, že **logaritmus poměru šancí je lineární funkcí featur**.

- **Šance (odds)** je poměr $\frac{p}{1-p}$. Pravděpodobnost 0,8 znamená šanci 4 : 1.
- **Logit** je logaritmus šance: $\ln\frac{p}{1-p}$.

Předpoklad modelu:

$$\ln\frac{p}{1-p} = w^T x + b$$

Když se z této rovnice vyjádří $p$, vyjde přesně sigmoida:

$$\frac{p}{1-p} = e^{w^Tx+b} \ \Rightarrow\ p = \frac{e^{w^Tx+b}}{1+e^{w^Tx+b}} = \frac{1}{1+e^{-(w^Tx+b)}}$$

Sigmoida je tedy inverzní funkce k logitu. Sigmoida není přidaná dodatečně kvůli hezkému tvaru, plyne z předpokladu o linearitě logitu.

> **[JEN KDYŽ SE PTAJÍ]** Odborně: logit je kanonická spojovací funkce Bernoulliho rozdělení v rámci zobecněných lineárních modelů (GLM).

### Co znamená váha

**[POCHOPIT]**

Zvýšení featury o jednu jednotku (po standardizaci o jednu směrodatnou odchylku) změní logit o $w_j$, tedy **vynásobí šanci faktorem $e^{w_j}$**.

Pro `Solids` s $w = 0{,}0604$: $e^{0{,}0604} = 1{,}062$, tedy růst šance na pitnost o 6,2 % na jednu směrodatnou odchylku. Zanedbatelný efekt, odpovídá korelaci 0,034.

---

## 4. Ztrátová funkce

Ztrátová funkce je **číslo, které měří, jak špatně model předpovídá na trénovacích datech**. Trénink znamená hledat takové $w$ a $b$, aby toto číslo bylo nejmenší. Bez ztrátové funkce není co minimalizovat a „učení" nemá definici.

Materiály uvádějí dvě cesty. Cesta A je v sheetu, cesta B je to, co dělá scikit-learn.

### Cesta A: metoda nejmenších čtverců

Sheet 2 ukazuje minimalizaci

$$\min_w \Big\| y - \frac{1}{1+e^{-Xw}}\Big\|^2$$

případně s regularizací $+ c\|w\|^2$. Tento zápis je nutné znát, protože je přímo v materiálech. Sheet ale sám poznamenává, že v praxi se používá metoda maximální věrohodnosti.

### Cesta B: maximální věrohodnost

**Věrohodnost** je pravděpodobnost, že by při daných vahách vznikla přesně ta data, která máme:

$$\mathcal{L}(w,b) = \prod_{i=1}^{n} \hat p_i^{\,y_i}\big(1-\hat p_i\big)^{1-y_i}$$

Jeden zápis pokrývá obě třídy. Pro $y_i = 1$ je $(1-\hat p_i)^{0} = 1$, zbyde $\hat p_i$. Pro $y_i = 0$ je $\hat p_i^{0} = 1$, zbyde $1-\hat p_i$. Model má tedy vysokou věrohodnost, když dává pitným vzorkům vysoké $\hat p$ a nepitným nízké.

Logaritmováním a otočením znaménka vznikne **log-loss** (binární křížová entropie).

**[ZPAMĚTI]**

$$J(w,b) = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i\ln \hat p_i + (1-y_i)\ln(1-\hat p_i)\Big]$$

**Proč logaritmus:**

- součin tisíců čísel menších než 1 by v počítači podtekl na nulu, součet ne
- součet se snáz derivuje než součin
- logaritmus je rostoucí funkce, takže maximum věrohodnosti nastává při stejných vahách jako minimum log-lossu

**Proč minus:** logaritmus čísla mezi 0 a 1 je záporný. Minus dělá ztrátu kladnou, aby se dala minimalizovat.

**Nejčastější chyba u zkoušky:** vynechané minus. Bez něj se funkce maximalizuje místo minimalizace.

### Jak se ztráta chová

Pro jeden vzorek s $y = 1$ zbyde z hranatých závorek $\ln\hat p$:

| Predikce modelu | Hodnota ztráty |
|---|---|
| $\hat p \to 1$ (jistě a správně) | $\to 0$ |
| $\hat p = 0{,}5$ (neví) | $\ln 2 \approx 0{,}69$ |
| $\hat p \to 0$ (jistě a špatně) | $\to \infty$ |

Model je tedy **tvrdě trestán za sebejisté omyly**. To ho vede k opatrným pravděpodobnostem kolem 0,5, když ve featurách žádný signál není. Přesně to se v této práci stalo (sekce 8).

---

## 5. Jak se hledá minimum ztráty

### Gradient

Gradient je vektor parciálních derivací ztráty podle parametrů. Ukazuje směr, kterým ztráta nejrychleji roste. Optimalizace jde proti němu.

$$\frac{\partial J}{\partial w_j} = \frac{1}{n}\sum_{i=1}^{n}\big(\hat p_i - y_i\big)x_{ij}, \qquad \frac{\partial J}{\partial b} = \frac{1}{n}\sum_{i=1}^{n}\big(\hat p_i - y_i\big)$$

**[POCHOPIT]** (soubor 08 vzorec B2)

**Význam:** gradient je vážený průměr featur, kde vahou je **chyba predikce** $\hat p_i - y_i$. Vzorky klasifikované správně a jistě mají chybu blízkou nule a do gradientu skoro nepřispívají. To sedí s tím, že sigmoida má na okrajích nulovou derivaci.

**Pozor na znaménko:** při minimalizaci ztráty je pořadí $\hat p - y$, ne obráceně.

> **[JEN KDYŽ SE PTAJÍ] Odvození ve třech krocích:**
> 1. $\dfrac{\partial J}{\partial \hat p} = -\left(\dfrac{y}{\hat p} - \dfrac{1-y}{1-\hat p}\right)$
> 2. $\dfrac{\partial \hat p}{\partial z} = \hat p(1-\hat p)$ (derivace sigmoidy ze sekce 2)
> 3. Vynásobením se zlomky zkrátí a zbyde $\hat p - y$. Nakonec $\dfrac{\partial z}{\partial w_j} = x_j$.

### Proč není uzavřené řešení

Podmínka minima $\sum_i(\sigma(z_i) - y_i)x_i = 0$ je transcendentní rovnice ($z_i$ je uvnitř exponenciály). Nejde ji rozřešit vzorcem jako normální rovnice u lineární regrese. Minimum se proto hledá **iterativně**, opakovanými kroky proti gradientu.

### Proč to nevadí

Úloha je **konvexní**, ztráta má tvar jednoho údolí. Konvexní úloha má jediné globální minimum, takže optimalizace nemůže uváznout jinde.

> **[JEN KDYŽ SE PTAJÍ]** Formálně: Hesián (matice druhých derivací) vychází $H = \frac{1}{n}X^T S X$ s $S = \mathrm{diag}\big(\hat p_i(1-\hat p_i)\big)$. Je pozitivně semidefinitní, protože všechny $\hat p_i(1-\hat p_i) > 0$. To je definice konvexity.

### Solver a max_iter

Scikit-learn používá solver **lbfgs**, kvazi-newtonovskou metodu, která aproximuje zakřivení ztráty z posledních několika gradientů. Je rychlejší než prostý gradientní sestup.

Výchozí `max_iter=100` zde nestačil ke konvergenci a scikit-learn vypsal varování. Proto je nastaveno `max_iter=1000`. Je to **jediná změna** proti výchozímu nastavení.

---

## 6. Regularizace

Regularizace je **přidání trestu za velké váhy** do ztrátové funkce, aby se model neupnul na šum. Scikit-learn ji dělá ve výchozím nastavení a minimalizuje

$$\min_{w,b}\ \frac{1}{2}\|w\|^2 + C\sum_{i=1}^{n}\ln\big(1 + e^{-\tilde y_i(w^Tx_i+b)}\big), \qquad \tilde y_i \in \{-1,+1\}$$

První člen je trest, druhý je log-loss (přepsaný pro labely −1 a +1).

**Pozor na obrácený význam parametru $C$:** $C$ je **převrácená** síla regularizace.

| $C$ | Trest | Váhy |
|---|---|---|
| malé | silný | malé |
| velké | slabý | velké |

Výchozí hodnota je $C = 1$.

### L2 proti L1

| Typ | Penalizace | Efekt |
|---|---|---|
| L2 (ridge) | $\|w\|^2$ | váhy spojitě zmenšuje, žádnou nevynuluje |
| L1 (lasso) | $\|w\|_1$ | tlačí váhy přesně na nulu, provádí výběr featur |

V práci je použita L2 (výchozí). L1 by nedávala smysl, žádná featura není redundantní (nejvyšší korelace dvojice featur je 0,17).

### Souvislost se škálováním

Penalizace $\|w\|^2$ je citlivá na měřítko featur. Featura v tisících ppm potřebuje malou váhu, featura v jednotkách NTU velkou, a stejný trest by je postihoval nerovnoměrně. **To je druhý důvod pro standardizaci**, vedle rychlejší konvergence.

---

## 7. Rozhodovací hranice

$$\hat y = 1 \iff \hat p \geq 0{,}5 \iff z \geq 0 \iff w^Tx + b \geq 0$$

Prahování pravděpodobnosti na 0,5 je totéž jako prahování skóre na nule.

Množina bodů $\{x : w^Tx + b = 0\}$ je **nadrovina**. V devíti rozměrech osmirozměrná, ve dvou rozměrech přímka. Vektor vah $w$ je normálou (kolmicí) této nadroviny, protože $\nabla(w^Tx + b) = w$, a posun $b$ ji posouvá od počátku.

Sheet 2 to ukazuje ve 2D: z rovnice $0{,}5 = x\cdot w + b$ plyne

$$x_2 = -\frac{w_1}{w_2}x_1 + \frac{b - 0{,}5}{w_2}$$

tedy klasická rovnice přímky se směrnicí $-\frac{w_1}{w_2}$.

**Důsledek:** model neumí zachytit zakřivenou hranici ani interakci mezi featurami typu „vysoké pH **při současně** nízké tvrdosti", dokud se featury ručně nerozšíří. Změřeno mimo notebook: `PolynomialFeatures(2)` zvedne F1 logistické regrese z 0,000 na 0,540, tedy skoro na úroveň lesa. To potvrzuje, že rozdíl mezi baseline a lesem způsobuje nelinearita, ne rodina modelu.

---

## 8. Co se stalo v této práci

Naučené váhy na standardizovaných datech, seřazené podle absolutní hodnoty:

| Featura | $w_j$ | $e^{w_j}$ |
|---|---|---|
| `Solids` | 0,0604 | 1,062 |
| `Chloramines` | 0,0423 | 1,043 |
| `ph` | 0,0290 | 1,029 |
| `Organic_carbon` | −0,0289 | 0,971 |
| `Sulfate` | −0,0173 | 0,983 |
| `Trihalomethanes` | 0,0086 | 1,009 |
| `Conductivity` | 0,0058 | 1,006 |
| `Hardness` | −0,0038 | 0,996 |
| `Turbidity` | 0,0024 | 1,002 |

Posun $b = -0{,}4477$.

### Klíčový výpočet k předvedení u tabule

Data jsou standardizovaná, takže průměrný vzorek má všechny featury nulové a jeho skóre je rovno posunu. Pravděpodobnost pro takový vzorek:

$$\sigma(-0{,}4477) = \frac{1}{1+e^{0{,}4477}} = \frac{1}{1+1{,}565} = 0{,}390$$

To je **přesně podíl pitných vzorků v datech** (39,01 %). Model se naučil apriorní pravděpodobnost (prevalenci) a featury s ní pohnou jen nepatrně.

### Proč model nikdy nepředpoví pitnou vodu

Aby predikce překročila práh 0,5, muselo by $\sum_j w_j x_j$ přesáhnout 0,4477. Při největší váze 0,0604 by to vyžadovalo hodnoty featur řádově sedm směrodatných odchylek od průměru správným směrem, což se v datech nevyskytuje.

Naměřená maxima $\hat p$: 0,4797 na testu, 0,4776 na tréninku. Ani jeden vzorek práh nepřekročí, model predikuje samé nuly. Odtud $TP = FP = 0$ a $PPV = TPR = F_1 = 0$. Model se chová identicky jako referenční podlaha.

---

## Kontrolní otázky k tomuto souboru

1. Napište sigmoidu, vyjmenujte její vlastnosti a odvoďte derivaci.
2. Proč se používá právě sigmoida a co je logit?
3. Napište log-loss a vysvětlete, proč logaritmus a proč minus.
4. Napište gradient log-lossu a řekněte, co znamená.
5. Proč nemá logistická regrese uzavřené řešení a proč to nevadí?
6. Co znamená parametr $C$ a jak souvisí se škálováním?
7. Spočítejte $\sigma(-0{,}4477)$ a vysvětlete, proč se to číslo rovná podílu pitných vzorků.

Pokračování: [06-matematika-strom-a-les.md](06-matematika-strom-a-les.md)
