# 13 Slovník pojmů

Opora. U každého pojmu je nejdřív věta lidsky, pak stručná odborná definice. Slouží k rychlému připomenutí, ne k učení zpaměti. Vzorce a čísla jsou v [08-vzorce-minimum.md](08-vzorce-minimum.md) a [09-cisla.md](09-cisla.md), souvislosti v souborech 03 až 07.

---

## Úloha a data

**Binární klasifikace**
Lidsky: model rozhoduje mezi dvěma možnostmi, tady pitná / nepitná.
Odborně: učení s učitelem, kde cílová proměnná nabývá dvou hodnot (0 a 1).

**Target (cílová proměnná, závislá proměnná)**
Lidsky: to, co se předpovídá.
Odborně: proměnná, kterou model odhaduje z featur; zde sloupec `Potability`.

**Featura (příznak, atribut, prediktor, feature)**
Lidsky: vstupní sloupec, ze kterého model předpovídá.
Odborně: nezávislá proměnná modelu; zde 9 numerických měření vody.

**Pozitivní a negativní třída**
Lidsky: pozitivní je ta třída, kterou hledáme (pitná), negativní ta druhá.
Odborně: konvence označení tříd 1 a 0; metriky precision a recall se počítají vůči pozitivní třídě.

**Nepoměr tříd (class imbalance)**
Lidsky: jedné třídy je v datech výrazně víc než druhé.
Odborně: nerovnoměrné zastoupení tříd; zde 61 % nepitných a 39 % pitných, tedy mírný nepoměr.

**Prevalence (apriorní pravděpodobnost, base rate, četnost třídy)**
Lidsky: jak často se pozitivní třída v datech vyskytuje, bez ohledu na featury.
Odborně: podíl pozitivních vzorků v populaci; zde 0,390.

**Slabý signál**
Lidsky: featury o výsledku skoro nic neříkají.
Odborně: nízká informační hodnota featur vůči targetu; zde korelace všech featur s targetem pod 0,04 a informační zisk nejlepšího dělení 0,0068.

**Korelace**
Lidsky: míra, jak spolu dvě čísla ladí; blízko nuly znamená žádný lineární vztah.
Odborně: Pearsonův koeficient v rozsahu −1 až 1; zde nejvyšší mezi dvojicí featur 0,17.

**Chybějící hodnota (NaN, missing value)**
Lidsky: v buňce tabulky nic není.
Odborně: neznámá hodnota featury pro daný vzorek; zde `Sulfate` 781, `ph` 491, `Trihalomethanes` 162.

**Imputace**
Lidsky: doplnění chybějících buněk nějakým rozumným odhadem.
Odborně: nahrazení chybějících hodnot; zde mediánem sloupce, `SimpleImputer(strategy='median')`.

**Medián**
Lidsky: prostřední hodnota seřazené řady, polovina dat je nad ní, polovina pod.
Odborně: 50. percentil; odolný vůči odlehlým hodnotám, na rozdíl od průměru.

**Odlehlá hodnota (outlier)**
Lidsky: hodnota daleko od zbytku dat.
Odborně: pozorování mimo obvyklý rozsah; zde detekováno pravidlem 1,5 · IQR, ponecháno, protože je fyzikálně platné.

**IQR (mezikvartilové rozpětí)**
Lidsky: rozpětí prostředních 50 % dat.
Odborně: rozdíl 75. a 25. percentilu; základ pravidla pro odlehlé hodnoty a škálování `RobustScaler`.

**Šikmost (skewness)**
Lidsky: jak moc je rozdělení nakloněné na jednu stranu místo souměrné.
Odborně: třetí standardizovaný moment; zde absolutní hodnota nejvýše 0,62, tedy rozdělení skoro symetrická.

**Multikolinearita**
Lidsky: dvě featury nesou skoro stejnou informaci.
Odborně: silná lineární závislost mezi featurami; zde neexistuje, nejvyšší korelace dvojice 0,17.

---

## Příprava dat

**Rozdělení dat (train/test split)**
Lidsky: část dat se schová a použije se až úplně na konci k ověření.
Odborně: rozdělení na trénovací a testovací sadu; zde 80 : 20, `train_test_split`.

**Trénovací a testovací sada**
Lidsky: na trénovací se model učí, na testovací se jen jednou změří.
Odborně: disjunktní podmnožiny dat; testovací sada se nesmí použít k žádnému rozhodnutí o modelu.

**Stratifikace**
Lidsky: při dělení se hlídá, aby poměr tříd zůstal všude stejný jako v celku.
Odborně: rozdělení se zachováním rozložení targetu; `stratify=y`, `StratifiedKFold`. Bez ní kolísá skóre menšinové třídy podle toho, jak dělení náhodně dopadlo.

**Data leakage (únik informace)**
Lidsky: do trénování nechtěně proteče informace z testu nebo z budoucnosti a výsledek je pak falešně dobrý.
Odborně: použití informace mimo trénovací fold; zde hrozí u mediánu imputace a parametrů škálování, brání mu split jako první krok a `Pipeline` fitovaná v každém foldu zvlášť.

**Škálování**
Lidsky: převod sloupců na srovnatelnou velikost, aby jeden nepřebil ostatní jen kvůli jednotkám.
Odborně: transformace rozsahu featur; zde `StandardScaler`.

**Standardizace (z-score, normalizace na nulový průměr)**
Lidsky: od hodnoty se odečte průměr sloupce a vydělí se jeho rozptylem.
Odborně: $z = (x - \mu)/\sigma$, výsledkem sloupec s průměrem 0 a odchylkou 1; $\mu$ a $\sigma$ jen z trénovací sady.

**StandardScaler / RobustScaler / MinMaxScaler**
Lidsky: tři způsoby škálování, liší se tím, čím centrují a čím dělí.
Odborně: StandardScaler průměrem a odchylkou, RobustScaler mediánem a IQR, MinMaxScaler do rozsahu 0 až 1; zvolen StandardScaler, data jsou skoro symetrická.

**Pipeline**
Lidsky: zřetězené kroky zpracování plus model, navenek se chovají jako jeden objekt.
Odborně: `sklearn.pipeline.Pipeline`, zde imputace mediánem, standardizace, model; fituje se jako celek, čímž brání leakage a zajišťuje oběma modelům shodně zpracovaná data.

**Fit / transform / predict**
Lidsky: fit se naučí parametry z dat, transform je použije, predict vrátí předpověď.
Odborně: `fit` odhadne parametry (mediány, $\mu$, $\sigma$, váhy), `transform` aplikuje preprocessing, `predict` vrací třídu.

**RANDOM_STATE (seed, reprodukovatelnost)**
Lidsky: pevné číslo, které zajistí, že „náhodné" kroky dopadnou pokaždé stejně.
Odborně: inicializace generátoru pseudonáhodných čísel; zde `RANDOM_STATE = 42` předané do splitu, modelů i CV.

---

## Modely

**Baseline (výchozí model, referenční model)**
Lidsky: jednoduchý model, proti kterému se poměřuje ten lepší.
Odborně: referenční klasifikátor; zde `LogisticRegression` bez ladění.

**DummyClassifier (referenční podlaha)**
Lidsky: „model", který hádá pořád stejně, nejčastější třídu; ukazuje minimum, které musí každý model překonat.
Odborně: `DummyClassifier(strategy='most_frequent')`; zde accuracy 0,610, F1 0,000.

**Logistická regrese**
Lidsky: model, který sečte featury s vahami a výsledek protlačí funkcí do pravděpodobnosti.
Odborně: lineární klasifikátor, $\hat p = \sigma(w^\top x + b)$, trénovaný minimalizací log-lossu.

**Lineární / nelineární model**
Lidsky: lineární odděluje třídy přímkou (rovinou), nelineární umí zakřivenou hranici.
Odborně: lineární hranice je nadrovina ve featurovém prostoru; strom a les skládají hranici z řezů rovnoběžných s osami.

**Sigmoida (logistická funkce)**
Lidsky: křivka ve tvaru S, převede libovolné číslo na hodnotu mezi 0 a 1.
Odborně: $\sigma(z) = 1/(1+e^{-z})$, $\sigma(0) = 0{,}5$; převádí skóre na pravděpodobnost.

**Logit (log-odds)**
Lidsky: to, co jde do sigmoidy; logaritmus poměru šancí.
Odborně: $z = \ln\frac{p}{1-p}$, inverze sigmoidy; logistická regrese ho modeluje lineárně.

**Váha (koeficient)**
Lidsky: číslo, které říká, jak moc daná featura ovlivní výsledek a kterým směrem.
Odborně: parametr $w_j$ lineárního modelu, naučený z dat; zde absolutní hodnota nejvýše 0,060.

**Posun (intercept, bias člen, absolutní člen)**
Lidsky: konstanta, kterou model přičítá vždy, nezávisle na featurách.
Odborně: parametr $b$; zde −0,448, což odpovídá $\sigma(-0{,}448) = 0{,}390$, tedy prevalenci.

**Rozhodovací práh (threshold)**
Lidsky: hranice pravděpodobnosti, od které model řekne „pitná".
Odborně: mez pro převod $\hat p$ na třídu; zde ponechán na 0,5.

**Rozhodovací strom**
Lidsky: řada otázek typu „je hodnota nad prahem?", které postupně rozdělí data.
Odborně: rekurzivní dělení featurového prostoru; v každém uzlu se volí featura a práh maximalizující informační zisk.

**Náhodný les (random forest)**
Lidsky: mnoho různých stromů, jejichž hlasy se zprůměrují.
Odborně: bagging rozhodovacích stromů s náhodným výběrem featur při každém dělení; `RandomForestClassifier`.

**Bagging (bootstrap aggregating)**
Lidsky: každý strom se učí na jiném náhodném výběru dat s opakováním, pak se výsledky spojí.
Odborně: trénink modelů na bootstrapových vzorcích a agregace predikcí; snižuje rozptyl odhadu.

**Bootstrap**
Lidsky: náhodný výběr vzorků z dat s vracením, stejně velký jako původní sada.
Odborně: výběr $n$ prvků s opakováním; zhruba 37 % vzorků do daného výběru nepadne.

**Out-of-bag (OOB)**
Lidsky: vzorky, které konkrétní strom neviděl, poslouží k jeho otestování zdarma.
Odborně: predikce na vzorcích mimo bootstrap; `oob_score_` zde 0,651.

**Nečistota (impurita)**
Lidsky: jak je uzel promíchaný; čistý uzel má jen jednu třídu.
Odborně: míra nehomogenity rozdělení tříd v uzlu; kvantifikuje se entropií nebo Gini.

**Entropie**
Lidsky: kolik bitů informace v průměru chybí k určení třídy náhodného vzorku z uzlu.
Odborně: $I_H(m) = -\sum_i p(i|m)\log_2 p(i|m)$; maximum 1 bit při poměru 50 : 50.

**Gini impurita**
Lidsky: pravděpodobnost, že se vzorek zařadí špatně, kdyby se třída losovala podle složení uzlu.
Odborně: $I_G(m) = 1 - \sum_i p(i|m)^2$; výchozí kritérium `RandomForestClassifier`.

**Informační zisk (information gain)**
Lidsky: o kolik dělení sníží nečistotu oproti stavu před ním.
Odborně: $IG = I(D_p) - \sum \frac{\#D_{child}}{\#D_p} I(D_{child})$; strom vybírá dělení, které ho maximalizuje.

**Důležitost featur (feature importance, MDI)**
Lidsky: o kolik daná featura přispěla k rozhodování lesa.
Odborně: součet váženého poklesu impurity přes všechny uzly dělící podle featury, průměrovaný přes stromy.

---

## Jak se model učí

**Ztrátová funkce (loss, kriteriální funkce)**
Lidsky: číslo, které měří, jak moc se model plete; učení ho zmenšuje.
Odborně: funkce parametrů vracející chybu na trénovacích datech; u logistické regrese log-loss.

**Log-loss (křížová entropie, logistická ztráta)**
Lidsky: trestá jistou chybnou předpověď hodně, jistou správnou skoro vůbec.
Odborně: $J = -\frac{1}{n}\sum [y\ln\hat p + (1-y)\ln(1-\hat p)]$, záporný logaritmus věrohodnosti.

**Věrohodnost (likelihood)**
Lidsky: jak pravděpodobná jsou pozorovaná data při daném nastavení modelu.
Odborně: součin pravděpodobností dat podle modelu; maximalizace věrohodnosti odpovídá minimalizaci log-lossu.

**Gradient**
Lidsky: směr, kterým ztráta nejrychleji roste; jde se proti němu.
Odborně: vektor parciálních derivací ztráty podle parametrů; u log-lossu $\frac{1}{n}\sum(\hat p_i - y_i)x_{ij}$.

**Gradientní sestup**
Lidsky: opakované malé kroky proti gradientu, dokud se ztráta neustálí.
Odborně: iterační optimalizace $w \leftarrow w - \eta \nabla J$; základ učení parametrických modelů.

**Solver**
Lidsky: algoritmus, který hledá váhy modelu.
Odborně: optimalizační metoda minimalizující ztrátu; zde `lbfgs`, kvazi-newtonovská metoda aproximující zakřivení z posledních gradientů.

**Konvergence**
Lidsky: iterace se ustálily, další kroky už nic nezlepší.
Odborně: změna parametrů i ztráty mezi kroky klesla pod toleranci; solver se pak zastaví.

**max_iter**
Lidsky: strop počtu kroků solveru.
Odborně: maximální počet iterací; zde zvýšen na 1000, protože výchozích 100 nestačilo ke konvergenci.

**Konvexní úloha**
Lidsky: funkce ztráty má tvar jednoho údolí, nelze uváznout jinde než na jejím dně.
Odborně: ztráta s pozitivně semidefinitním Hesiánem má jediné globální minimum; platí pro logistickou regresi.

**Regularizace**
Lidsky: přidání trestu za velké váhy, aby se model neupnul na šum.
Odborně: penalizace normy vah v účelové funkci; L2 trestá $\|w\|^2$, L1 $\|w\|_1$.

**Parametr C**
Lidsky: páčka, jak silná regularizace je; malé C znamená silný trest.
Odborně: převrácená síla regularizace v `LogisticRegression`; zde výchozí hodnota 1,0.

---

## Hyperparametry a validace

**Parametr modelu**
Lidsky: číslo, které se model naučí sám z dat.
Odborně: veličina odhadovaná trénováním; váhy logistické regrese, prahy a struktura stromů.

**Hyperparametr**
Lidsky: nastavení, které se zvolí předem a učení ho nemění.
Odborně: konfigurace modelu volená mimo trénink; u lesa `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, `class_weight` a další.

**Cross-validace (křížová validace, CV)**
Lidsky: trénovací data se rozdělí na díly a model se opakovaně testuje na jednom dílu, trénuje na zbytku; výsledky se zprůměrují.
Odborně: $K$-násobné rozdělení, každý vzorek právě jednou ve validační části; snižuje rozptyl odhadu výkonu oproti jedinému holdoutu.

**Fold (díl)**
Lidsky: jeden z dílů, na které CV rozřeže data.
Odborně: podmnožina trénovací sady; zde $K = 5$, každý fold 524 vzorků, trénink na 2096.

**StratifiedKFold**
Lidsky: dělení do foldů, které v každém foldu zachová poměr tříd.
Odborně: varianta $K$-fold se stratifikací targetu; zde s `shuffle=True` a pevným seedem.

**Holdout**
Lidsky: jednorázově odložená část dat pro ověření.
Odborně: jediné rozdělení train/validace; má vyšší rozptyl skóre než CV.

**GridSearchCV / RandomizedSearchCV**
Lidsky: automatické zkoušení kombinací hyperparametrů, mřížka projede všechny, random jen náhodný vzorek.
Odborně: hledání hyperparametrů s vestavěnou CV; zde `RandomizedSearchCV`, 30 kombinací, 5 foldů, 150 fitů, `scoring='f1'`.

**scoring**
Lidsky: metrika, podle které tuning vybírá nejlepší nastavení.
Odborně: kriteriální funkce optimalizovaná při výběru hyperparametrů; zde F1.

**Fit**
Lidsky: jedno natrénování modelu.
Odborně: jeden běh `fit`; při CV jich je počet foldů krát počet kombinací.

**Nested CV (vnořená CV)**
Lidsky: jedna smyčka ladí hyperparametry, druhá kolem ní nezávisle měří výkon.
Odborně: vnitřní CV pro tuning, vnější pro odhad chyby; zde nepoužita, testovací sada je oddělená předem.

**Podtrénování (underfitting)**
Lidsky: model je moc jednoduchý, nezachytí ani strukturu trénovacích dat.
Odborně: vysoký bias; trénovací i validační chyba jsou velké.

**Přetrénování (overfitting)**
Lidsky: model se naučil i šum trénovacích dat a na nových datech selhává.
Odborně: vysoký rozptyl; nízká trénovací chyba, výrazně vyšší validační.

**Bias a variance (zkreslení a rozptyl)**
Lidsky: bias je systematická chyba z přílišné jednoduchosti, variance je citlivost na konkrétní trénovací data.
Odborně: rozklad očekávané chyby na $\text{bias}^2 + \text{variance} + \text{neredukovatelný šum}$.

**Váhy tříd (class_weight='balanced')**
Lidsky: menšinová třída dostane při učení větší důraz, aby ji model nepřehlížel.
Odborně: přenásobení příspěvku vzorku ke ztrátě podle $w_k = n/(K n_k)$; efekt odpovídá posunu prahu na prevalenci.

---

## Metriky

**Matice záměn (confusion matrix)**
Lidsky: tabulka čtyř čísel, kolikrát model trefil a kolikrát se spletl kterým směrem.
Odborně: kontingenční tabulka realita krát predikce; `sklearn` ji vrací s realitou v řádcích, materiály učitele transponovanou.

**TP, TN, FP, FN**
Lidsky: TP a TN jsou správně; FP je falešný poplach, FN je přehlédnutí.
Odborně: true/false positive/negative; zde 126, 295, 105, 130 (les po tuningu, test).

**P a N**
Lidsky: celkový počet skutečně pozitivních a skutečně negativních vzorků.
Odborně: $P = TP + FN$, $N = TN + FP$; zde 256 a 400.

**Accuracy (přesnost)**
Lidsky: podíl všech správných rozhodnutí.
Odborně: $(TP+TN)/(P+N)$; při nepoměru tříd zavádějící, proto není hlavní metrikou.

**Precision (PPV, prediktivní hodnota pozitivního testu)**
Lidsky: z vody označené za pitnou, kolik jí opravdu pitné je.
Odborně: $TP/(TP+FP)$; zde 0,545. Závisí i na prevalenci, ne jen na modelu.

**Recall (TPR, senzitivita, úplnost)**
Lidsky: ze skutečně pitné vody, kolik jí model najde.
Odborně: $TP/(TP+FN)$; zde 0,492.

**Specificita (TNR)**
Lidsky: ze skutečně nepitné vody, kolik jí model správně označí.
Odborně: $TN/(TN+FP)$; zde 0,738.

**FPR (false positive rate)**
Lidsky: jaká část nepitné vody projde jako pitná.
Odborně: $FP/N = 1 - TNR$; zde 0,263.

**F1 skóre**
Lidsky: společná známka pro precision a recall, stažená dolů tou horší z nich.
Odborně: harmonický průměr $2\cdot\frac{PPV\cdot TPR}{PPV+TPR}$; nulový, pokud je jedna složka nulová. Hlavní metrika práce.

**Harmonický průměr**
Lidsky: průměr, který táhne dolů menší z hodnot víc než obyčejný průměr.
Odborně: převrácená hodnota průměru převrácených hodnot; pro kladná čísla $\le$ geometrický $\le$ aritmetický.

**ROC křivka**
Lidsky: graf, jak se mění zásah a falešný poplach, když se posouvá práh.
Odborně: body $(FPR, TPR)$ přes všechny prahy, z $(0,0)$ do $(1,1)$; diagonála je náhoda.

**ROC-AUC**
Lidsky: pravděpodobnost, že náhodný pitný vzorek dostane vyšší skóre než náhodný nepitný.
Odborně: plocha pod ROC křivkou; 0,5 náhoda, nezávislá na prahu i prevalenci. Zde les 0,660, logistická regrese 0,548.

**Predikovaná pravděpodobnost**
Lidsky: číslo 0 až 1, jak si je model jistý, že jde o pitnou vodu.
Odborně: výstup `predict_proba`; u logistické regrese zde nejvýše 0,480, tedy nikdy nepřekročí práh 0,5.

---

## Kontrolní otázky k tomuto souboru

1. Jaký je rozdíl mezi parametrem a hyperparametrem? Uveďte příklad od každého.
2. Vysvětlete vlastními slovy stratifikaci a řekněte, kde v projektu je použita dvakrát.
3. Co je data leakage a jak mu brání pořadí kroků a `Pipeline`?
4. Proč F1 odhalí model ignorující menšinovou třídu a accuracy ne?
5. Co znamená konvergence a proč bylo nutné zvýšit `max_iter`?

Pokračování: [09-cisla.md](09-cisla.md)
