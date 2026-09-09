# 07 Validace, leakage a tuning

Úroveň 3. Poslední matematický soubor. Témata: proč se dělí data, jak funguje cross-validace, co je bias a variance, jak se hledají hyperparametry, co dělají váhy tříd a rozhodovací práh.

## Co si z celého souboru odnést

Aby se dalo věřit, že model funguje i na nových datech, musí se výkon měřit na datech, která model při učení neviděl. Odtud plyne split, cross-validace a zákaz sahat na testovací sadu. **Data leakage** je jakýkoli únik informace z testu do tréninku, po kterém je výsledek falešně dobrý.

Zpaměti (soubor 08):

- standardizace $z_i = (x_i - \mu_i)/\sigma_i$
- váhy tříd $w_k = n/(K n_k)$

Zbytek je o porozumění: co je bias a variance, proč random search stačí, proč je CV skóre optimistické, proč práh zůstal na 0,5.

## Značení

| Symbol | Význam |
|---|---|
| $\mu_i$, $\sigma_i$ | průměr a směrodatná odchylka $i$-tého sloupce |
| $D_{\text{train}}$, $D_{\text{test}}$ | trénovací a testovací sada |
| $K$ | počet foldů v cross-validaci (zde 5), nebo počet tříd u vah tříd (zde 2) |
| $n$, $n_k$ | počet vzorků celkem a počet vzorků třídy $k$ |
| $\pi$ | prevalence, podíl pozitivní třídy |

---

## 1. Předzpracování a leakage

### Standardizace

**[ZPAMĚTI]** (soubor 08 vzorec A8). $\mu_i$ je průměr sloupce, $\sigma_i$ jeho směrodatná odchylka.

$$z_i = \frac{x_i - \mu_i}{\sigma_i}$$

Výsledný sloupec má průměr 0 a rozptyl 1. Nazývá se z-score.

> **[JEN KDYŽ SE PTAJÍ] Alternativy z materiálů.**
> Min-max: $x' = \frac{x - \min}{\max - \min} \in \langle 0,1\rangle$. Citlivý na jedinou extrémní hodnotu, která stlačí zbytek dat do úzkého pásma.
> `RobustScaler` používá medián a IQR, tedy statistiky odolné vůči odlehlým hodnotám, a hodí se u šikmých rozdělení. Zde je šikmost do 0,62, proto `StandardScaler`.

### Fit a transform

`fit()` spočítá parametry transformace z dat, `transform()` je aplikuje.

| Objekt | Co si uloží při `fit()` |
|---|---|
| `SimpleImputer(strategy='median')` | medián každého sloupce |
| `StandardScaler` | průměr a směrodatnou odchylku každého sloupce |

**Trénovací sada prochází `fit_transform()`, testovací pouze `transform()`** s parametry z trénovací sady.

Kontrolní důkaz z notebooku: po zpracování má trénovací sada přesně nulový průměr a jednotkový rozptyl, zatímco testovací se odchyluje (průměry −0,106 až 0,076, odchylky 0,949 až 1,037). Právě tato odchylka dokazuje, že se testovací data na výpočtu nijak nepodílela.

### Data leakage

Leakage je únik informace z testu (nebo z budoucnosti) do tréninku. Testovací skóre pak přestává být poctivým odhadem chyby na nových datech a **systematicky ji nadhodnocuje**.

> **[JEN KDYŽ SE PTAJÍ] Formálně.** Předzpracování je funkce $T_\theta$ s parametry $\theta$ odhadnutými z dat. Správně: $\theta = \hat\theta(D_{\text{train}})$, pak $D'_{\text{test}} = T_\theta(D_{\text{test}})$. Leakage nastane, pokud $\theta = \hat\theta(D_{\text{train}} \cup D_{\text{test}})$.

Tři místa, kde by v této práci leakage vznikl:

| Typ | Konkrétně zde | Obrana |
|---|---|---|
| přes předzpracování | medián imputace, průměr a odchylka scaleru | split jako první krok, `Pipeline` |
| přes výběr modelu | hyperparametry vybrané podle testovací sady | tuning běží jen na trénovací sadě |
| přes cíl | featura odvozená z labelu | nehrozí, všech 9 featur je fyzikální měření |

### Cena imputace

**[POCHOPIT]**

Nechť ve sloupci chybí $m$ z $n$ hodnot a všechny se nahradí mediánem. Rozptyl doplněného sloupce klesne přibližně v poměru

$$\frac{s^2_{\text{po}}}{s^2_{\text{před}}} \approx \frac{n-m}{n-1}$$

protože $m$ nových hodnot má nulovou odchylku od středu.

U `Sulfate` chybí 781 z 3276 hodnot, rozptyl tedy klesne zhruba o 24 %. V histogramu vznikne umělý vrchol na mediánu a 781 vzorků dostane hodnotu, která nenese informaci. To je přiznaná cena za zachování 38,61 % řádků.

---

## 2. Cross-validace

Jeden holdout (jedno rozdělení na train a validaci) dá skóre, které silně závisí na tom, které vzorky náhodou padly kam. Cross-validace to zprůměruje.

### Princip

Trénovací data se rozdělí na $K$ přibližně stejných dílů $F_1,\dots,F_K$. Pro každé $k$ se model natrénuje na všem kromě $F_k$ a ohodnotí na $F_k$:

$$CV = \frac{1}{K}\sum_{k=1}^{K}\text{skóre}\big(\hat f^{(-k)}, F_k\big)$$

Každý vzorek je právě jednou ve validační části. Výsledkem je průměr z $K$ hodnot, jehož rozptyl je nižší než u jediného holdoutu.

Zde $K = 5$: každý fold má 524 vzorků, model trénuje na 2096.

### Volba K

| $K$ | Zkreslení odhadu | Rozptyl odhadu | Cena |
|---|---|---|---|
| malé (2) | pesimistické, trénuje se na málo datech | nízký | 2 fity |
| střední (5 nebo 10) | přijatelné | přijatelný | standard |
| $K = n$ (leave-one-out) | minimální | vysoký, trénovací sady se skoro překrývají | $n$ fitů |

Pětka je standardní kompromis. Při 10 foldech by tuning znamenal 300 fitů místo 150 a u slabého signálu by se výsledek nezměnil.

### Stratifikace a míchání

`StratifiedKFold` rozděluje tak, aby každý fold měl poměr tříd blízký celku. Bez ní by při 39 % pozitivních a 524 vzorcích na fold poměr kolísal a metriky menšinové třídy by kolísaly s ním.

`shuffle=True` s pevným `random_state` navíc rozbije případné uspořádání dat podle pořadí v souboru.

### Proč musí být preprocessing uvnitř

Kdyby se imputace a škálování provedly jednou předem, každý validační fold by obsahoval informaci ze zbytku dat (leakage). `Pipeline` se fituje jako celek, takže v každém foldu vznikají medián i parametry škálování znovu, jen ze čtyř pětin trénovacích dat.

---

## 3. Proč je CV skóre vyšší než testovací

Naměřeno: F1 vyladěného lesa je 0,559 v cross-validaci a 0,517 na testovací sadě. Rozdíl 0,042.

**Příčina je vychýlení výběrem** (selection bias). Z 30 kombinací hyperparametrů se vybere ta s nejvyšším CV skóre. Maximum ze zašuměných odhadů systematicky přeceňuje.

> **[JEN KDYŽ SE PTAJÍ]** Formálně $\mathbb{E}\big[\max_{1\le i\le m}\widehat S_i\big] > \max_{1\le i\le m} S_i$ pro $m = 30$ kandidátů.

**Formulace pro zkoušku:** CV skóre bylo použito k výběru, a proto je mírně optimistické. Testovací sada byla použita jednou a jen k měření, takže její výsledek je nestranný. Rozdíl 0,042 přesně odpovídá očekávané velikosti tohoto jevu.

**Nested CV** je korektní řešení, když je potřeba nestranný odhad a zároveň ladit hyperparametry bez oddělené testovací sady: vnitřní smyčka ladí, vnější měří. Cena je součin obou počtů foldů. Zde není potřeba, protože testovací sada je oddělená předem.

---

## 4. Bias a variance

Dva zdroje chyby modelu. **Bias** (zkreslení) je chyba z přílišné jednoduchosti modelu, ten se podučí. **Variance** (rozptyl) je citlivost na konkrétní trénovací data, model se přeučí. Snížení jednoho obvykle zvýší druhé.

Materiály (sheet 1-a) toto téma zavádějí u regrese a přeučení. Rozklad očekávané čtvercové chyby:

**[POCHOPIT, psát se nemusí]**

$$\mathbb{E}\big[(y - \hat f(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f(x)] - f(x)\big)^2}_{\text{zkreslení}^2} + \underbrace{\mathbb{E}\big[(\hat f(x) - \mathbb{E}[\hat f(x)])^2\big]}_{\text{rozptyl}} + \underbrace{\sigma^2}_{\text{neredukovatelný šum}}$$

- **Zkreslení (bias):** systematická chyba plynoucí z toho, že třída modelů neobsahuje pravdivou funkci. Model je příliš jednoduchý.
- **Rozptyl (variance):** citlivost modelu na konkrétní trénovací data. Model je příliš složitý.
- **Neredukovatelný šum:** Bayesova chyba, žádnou volbou modelu se nesníží.

Pro klasifikaci s 0-1 ztrátou rozklad není aditivní, používá se jako kvalitativní rámec.

### Jak se to projevilo v této práci

| Model | Zkreslení | Rozptyl | Výsledek |
|---|---|---|---|
| logistická regrese | vysoké, rovná hranice | nízký | F1 0,000, podučená |
| jeden hluboký strom | nízké | vysoký | nepoužit samostatně |
| náhodný les | nízké | snížený průměrováním | F1 0,517 |

Zde je **dominantní třetí člen**, neredukovatelný šum. Odtud strop 0,65 až 0,70 accuracy.

**Regularizace je vždy nástroj na výměnu rozptylu za zkreslení:** parametr $C$ u logistické regrese, `min_samples_leaf` a `max_depth` u stromů.

---

## 5. Hledání hyperparametrů

### Parametr proti hyperparametru

| | Parametry | Hyperparametry |
|---|---|---|
| kdo je určí | učení z dat | člověk nebo hledání |
| kdy | během `fit()` | před `fit()` |
| příklady zde | váhy $w$, bias $b$, prahy a struktura stromů | `C`, `n_estimators`, `max_depth`, `class_weight` |
| kde se vybírají | na trénovacích datech | na validačních datech, **nikdy na testovacích** |

### Grid search proti random search

**Grid search** prohledá kartézský součin všech hodnot:

$$N_{\text{fit}} = K \cdot \prod_j |V_j|$$

Zde by to bylo $5 \cdot (4\cdot5\cdot4\cdot4\cdot3\cdot2) = 5\cdot 1920 = 9600$ fitů. Při 1,4 s na fit zhruba 3,7 hodiny.

**Random search** vylosuje pevný počet kombinací:

$$N_{\text{fit}} = K \cdot n_{\text{iter}} = 5 \cdot 30 = 150 \text{ fitů}$$

Změřeno zhruba půl minuty při `n_jobs=-1`.

### Proč náhodné losování stačí

Pokud tvoří dobrá nastavení podíl $q$ prostoru, pravděpodobnost, že alespoň jedno z $n$ losování do této oblasti trefí, je

$$P = 1 - (1-q)^{n}$$

| $q$ | $n = 30$ |
|---|---|
| 5 % nejlepších | $1 - 0{,}95^{30} = 0{,}785$ |
| 10 % nejlepších | $1 - 0{,}90^{30} = 0{,}958$ |

**Klíčová vlastnost: tato pravděpodobnost nezávisí na počtu dimenzí**, zatímco velikost mřížky s dimenzí roste exponenciálně. Druhý argument: pokud na výsledku reálně záleží jen několika hyperparametrům, mřížka plýtvá tím, že opakovaně zkouší tytéž hodnoty důležitého parametru. Náhodné losování vyzkouší $n$ různých hodnot každého z nich.

### Konfigurace v práci

```python
param_distributions = {
    'model__n_estimators': [100, 200, 400, 600],
    'model__max_depth': [None, 5, 10, 15, 20],
    'model__min_samples_split': [2, 5, 10, 20],
    'model__min_samples_leaf': [1, 2, 4, 8],
    'model__max_features': ['sqrt', 'log2', None],
    'model__class_weight': [None, 'balanced'],
}
```

Prefix `model__` adresuje krok pipeline pojmenovaný `model`. Dvojité podtržítko je oddělovač kroku a parametru.

**Nalezené optimum:** `n_estimators=400`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=8`, `max_features='log2'`, `class_weight='balanced'`, CV F1 = 0,559.

---

## 6. Nevyvážené třídy

Pozitivní třída (pitná) tvoří jen 39 %. Model se pak může „schovat" do většinové třídy. Jedna z obran je zvýšit váhu chyb na menšinové třídě.

### Váhy tříd

Sheet 3 zmiňuje váhy tříd, undersampling, oversampling a SMOTE jako možnosti.

`class_weight='balanced'` počítá váhu nepřímo úměrně zastoupení třídy.

**[ZPAMĚTI]** (soubor 08 vzorec B3)

$$w_k = \frac{n}{K \cdot n_k}$$

kde $n$ je počet vzorků, $K$ počet tříd a $n_k$ počet vzorků třídy $k$.

Dosazení na trénovací sadě ($n = 2620$, $K = 2$, $n_0 = 1598$, $n_1 = 1022$):

$$w_0 = \frac{2620}{2\cdot 1598} = 0{,}820, \qquad w_1 = \frac{2620}{2\cdot 1022} = 1{,}282, \qquad \frac{w_1}{w_0} = 1{,}564$$

Chyba na pitném vzorku tedy váží 1,56krát víc než chyba na nepitném.

Kam váhy vstupují:

- u logistické regrese do ztrátové funkce jako násobek u každého sčítance,
- u stromu do **vážených četností tříd**, ze kterých se počítá impurita.

### Vážení je jen posun prahu

Vážení poměrem $r = w_1/w_0$ odpovídá přibližně prahování na

$$\tau = \frac{1}{1+r} = \frac{1}{1+1{,}564} = 0{,}390$$

což je **přesně prevalence pozitivní třídy**. Vážení tříd tedy nedělá nic magického, jen posouvá rozhodovací práh z 0,5 směrem k podílu menšinové třídy.

### Naměřený dopad

Cross-validace, náhodný les:

| Metrika | bez vah | `balanced` | změna |
|---|---|---|---|
| F1 | 0,453 | 0,559 | +0,106 |
| recall | 0,349 | 0,553 | +0,204 |
| precision | 0,648 | 0,566 | −0,082 |
| accuracy | 0,672 | 0,661 | −0,011 |

**Učebnicová výměna:** recall vzroste, precision klesne, F1 vyroste (harmonický průměr těží z vyrovnání složek), accuracy mírně klesne (přibylo falešně pozitivních).

> **[JEN KDYŽ SE PTAJÍ] Alternativy k vahám.**
> | Metoda | Princip | Riziko |
> |---|---|---|
> | undersampling | zahodí část většinové třídy | ztráta dat, zde by ubylo 576 vzorků |
> | oversampling | duplikuje menšinovou třídu | přeučení na duplikátech |
> | SMOTE | syntetické vzorky na spojnicích mezi sousedy menšinové třídy | v prostoru bez shluků vytváří vzorky uvnitř druhé třídy |
> | posun prahu | mění se jen práh, model se netrénuje znovu | vyžaduje samostatný výběr prahu |
>
> Zvoleny váhy tříd jako hyperparametr: nemění data, nevyžadují další knihovnu a jejich efekt je měřitelný v tabulce.

---

## 7. Rozhodovací práh a kalibrace

### Práh

Práh 0,5 je výchozí, ne optimální. Pro každou metriku existuje jiný optimální práh:

- práh minimalizující chybovost je 0,5 jen při vyvážených třídách a stejně drahých chybách,
- práh maximalizující F1 leží u nevyvážených dat obvykle níž,
- při známých nákladech chyb je optimální $\tau^* = \frac{c_{FP}}{c_{FP} + c_{FN}}$.

**Změřeno pro tuto práci:** F1-optimální práh na trénovací cross-validaci je 0,44. Na testu by zvedl F1 z 0,517 na 0,537, ale accuracy by klesla z 0,642 na 0,553, tedy **pod referenční podlahu 0,610**, a precision z 0,545 na 0,451. Proto práh zůstal na 0,5.

### Kalibrace

Model je kalibrovaný, pokud mezi vzorky s predikcí kolem 0,7 je skutečně zhruba 70 % pozitivních.

- **Logistická regrese je kalibrovaná ze své podstaty**, protože přímo minimalizuje log-loss.
- **Náhodný les obvykle není.** Průměrování mnoha stromů stahuje predikce ke středu, takže model podceňuje jistotu na krajích. Zde se to projevuje rozsahem predikcí 0,20 až 0,87 místo plného intervalu.

> **[JEN KDYŽ SE PTAJÍ]** Náprava by byla `CalibratedClassifierCV`, ale metriky založené na tvrdé predikci by se nezměnily, protože kalibrace je monotónní transformace a mění jen to, kde leží práh.

---

## 8. Kde model chybuje

Z 656 testovacích vzorků:

| Pásmo predikované pravděpodobnosti | Počet vzorků | Chybovost |
|---|---|---|
| 0,4 až 0,6 | 379 | 42,7 % |
| mimo toto pásmo | 277 | 26,4 % |

Model tedy nechybuje náhodně. Chybuje tam, kde je jeho výstup blízko prahu, a v tom pásmu je jeho chybovost blízko házení mincí. To je typické chování modelu bez signálu.

---

## 9. Reprodukovatelnost

`RANDOM_STATE = 42` se předává všemu, co pracuje s náhodou:

| Kde | Co ovlivňuje |
|---|---|
| `train_test_split` | které vzorky padnou do testu |
| `RandomForestClassifier` | bootstrap a výběr featur při dělení |
| `StratifiedKFold(shuffle=True)` | rozdělení do foldů |
| `RandomizedSearchCV` | které kombinace se vylosují |

Bez pevného seedu dá každé spuštění jiné výsledky a nelze tvrdit, že model A je lepší než model B, protože rozdíl by mohl pocházet jen z jiného náhodného rozdělení dat.

---

## 10. Výpočetní složitost a naměřené časy

| Operace | Složitost | Naměřeno |
|---|---|---|
| logistická regrese, jedna iterace | $O(nd)$ | fit 0,005 s |
| logistická regrese, predikce | $O(nd)$ | 1 ms na 656 vzorků |
| stavba jednoho stromu | $O(m\,n\log^2 n)$ | |
| náhodný les, trénink | $O(B\,m\,n\log^2 n)$ | 1,7 s (400 stromů) |
| náhodný les, predikce | $O(B\cdot\text{hloubka})$ na vzorek | 36 ms na 656 vzorků |
| `RandomizedSearchCV` | $K\cdot n_{\text{iter}}$ fitů | zhruba 30 s |

Les je proti logistické regresi zhruba 340krát pomalejší v tréninku a 36krát v predikci, a za to nabízí F1 0,517 proti 0,000.

---

## Kontrolní otázky k tomuto souboru

1. Napište standardizaci a řekněte, z čeho se počítají $\mu$ a $\sigma$.
2. Vyjmenujte tři typy leakage a řekněte, co jim v práci brání.
3. Jak funguje pětinásobná cross-validace a proč je lepší než jeden holdout?
4. Proč je CV skóre 0,559 vyšší než testovací 0,517?
5. Vysvětlete tři členy rozkladu chyby a řekněte, který je zde dominantní.
6. Kolik fitů by měl grid search a kolik měl random search?
7. Napište váhy tříd, dosaďte a ukažte, že odpovídají posunu prahu na prevalenci.
8. Proč práh zůstal na 0,5?

Pokračování: [08-vzorce-minimum.md](08-vzorce-minimum.md)
