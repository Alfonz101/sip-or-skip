# 14 Výklad u zkoušky

Scénář pro mluvení nad otevřeným notebookem. Pořadí odpovídá buňkám v `water-drinkability-classification.ipynb`, takže se dá číst shora dolů a zároveň scrollovat notebookem.

Soubor je samonosný: každý pojem je vysvětlený dřív, než se použije, a každý vzorec má rozepsaná všechna písmena. Čísla jsou uvedena jen tam, kde nesou pointu; úplný seznam je v [09-cisla.md](09-cisla.md).

---

## Jak soubor používat

Každá část má stejnou stavbu:

| Značka | Co s tím |
|---|---|
| **Pojmy** | definice, které musí být v hlavě dřív, než se o dané části začne mluvit. Vždy nejdřív lidsky, pak odborně. |
| citovaná věta | jedna hotová věta, kterou se dá část otevřít. Zbytek se dopovídá vlastními slovy. |
| odrážky | co k tomu dodat, když je prostor. Ne odříkávat všechno, vybrat podle reakce. |
| **Když se zeptá** | odpověď na nejpravděpodobnější dotaz k té části. |

Pravidlo pro mluvení: k jedné buňce dvě až čtyři věty, pak pauza. Zkoušející si sám řekne, kam chce jít hlouběji.

---

## Vstup: čím práci otevřít

**Pojmy**

**Klasifikace**
Lidsky: model má zařadit vzorek do jedné ze škatulek.
Odborně: úloha, kde je cílová proměnná kategorie. Binární klasifikace má škatulky dvě.

**Učení s učitelem (supervised learning)**
Lidsky: model se učí na příkladech, u kterých je předem známá správná odpověď.
Odborně: z dvojic (vstup, správný výstup) se hledá funkce, která vstup na výstup zobrazuje.

**Featura (příznak, prediktor)**
Lidsky: jeden vstupní sloupec, ze kterého se předpovídá.
Odborně: nezávislá proměnná modelu. Zde 9 numerických měření vzorku vody.

**Cílová proměnná (target)**
Lidsky: to, co se předpovídá.
Odborně: závislá proměnná. Zde sloupec `Potability` s hodnotami 0 a 1.

![Postup práce](img/00-postup-prace.png)

> „Úloha je binární klasifikace s učitelem: z devíti fyzikálně-chemických měření vzorku vody se rozhoduje, jestli je voda pitná. Práce má pět kroků, přičemž pořadí prvních dvou je podstatné, protože jakmile se z dat začne cokoli počítat, musí být data už rozdělená."

- Motivace ze zadání: model jako rychlý předběžný filtr před laboratorním testem.
- Není to regrese, protože výstupem je kategorie, ne spojité číslo.
- Data pocházejí z veřejného datasetu na Kaggle, 3276 vzorků.
- Hlavní výsledek práce je zjištění, že v datech skoro žádný signál není, a je doložený třemi nezávislými způsoby.

**Když se zeptá, co je na práci nejzajímavější:** to, že se dá doložit, kde je strop. Label v datech nevznikl z těch devíti veličin, které jsou k dispozici, a to jde ukázat na korelacích, na informačním zisku nejlepšího dělení i na porovnání s hygienickými limity, které dataset sám cituje.

---

## Buňka 1: importy a konstanty

**Pojmy**

**Reprodukovatelnost**
Lidsky: dvě spuštění téhož kódu dají tentýž výsledek.
Odborně: fixace generátoru náhodných čísel tak, aby náhodné kroky proběhly pokaždé stejně.

**`random_state` (seed)**
Lidsky: číslo, kterým se náhoda „zamkne".
Odborně: inicializační hodnota pseudonáhodného generátoru.

> „V první buňce jsou importy a jedna konstanta, `RANDOM_STATE = 42`, která se předává všemu, co pracuje s náhodou."

- Kde se předává: rozdělení dat, inicializace modelů, rozdělení do foldů při cross-validaci, losování kombinací při tuningu.
- Bez toho by každé spuštění dalo jiná čísla a nešlo by tvrdit, že jeden model je lepší než druhý. Rozdíl by mohl pocházet jen z jiného náhodného rozdělení.
- Hodnota 42 nemá význam, je to konvence.

---

## 1.1 Načtení a čištění dat

### Buňky 2 a 3: načtení, typy, duplicity, rozložení tříd

**Pojmy**

**Nepoměr tříd (class imbalance)**
Lidsky: jedné třídy je v datech víc než druhé.
Odborně: nerovnoměrné zastoupení tříd v datech. Zde 61 % nepitných a 39 % pitných, tedy mírný nepoměr.

**Referenční podlaha (baseline floor)**
Lidsky: výsledek, kterého dosáhne i model, který se nic nenaučil.
Odborně: skóre triviálního klasifikátoru; každý smysluplný model ho musí překonat.

> „Dataset má 3276 řádků, devět numerických featur typu `float64` a cílovou proměnnou. Žádné duplicity, takže není co odstraňovat, a protože jsou všechny featury číselné, není potřeba žádné kódování kategorických hodnot."

- Poměr tříd 61 ku 39 znamená, že klasifikátor, který bude pořád tvrdit „nepitná", dosáhne accuracy 61 %. To je podlaha, se kterou se pak porovnávají všechny modely.
- Nepoměr je mírný. Za problematický se považuje spíš poměr 90 ku 10.
- Právě kvůli tomu nemůže být hlavní metrikou accuracy.

### Buňka 4: chybějící hodnoty a kontrola rozsahů

**Pojmy**

**Chybějící hodnota (NaN)**
Lidsky: v buňce tabulky prostě nic není.
Odborně: neznámá hodnota featury u daného vzorku.

**Imputace**
Lidsky: doplnění prázdné buňky rozumným odhadem.
Odborně: nahrazení chybějící hodnoty odhadem z dostupných dat.

**Medián**
Lidsky: prostřední hodnota seřazené řady.
Odborně: 50. percentil. Na rozdíl od průměru ho jedna extrémní hodnota neposune.

> „Chybí 1434 hodnot ve třech sloupcích, `Sulfate`, `ph` a `Trihalomethanes`. Alespoň jedna hodnota chybí skoro u dvou pětin řádků, takže je zahodit nepřipadá v úvahu a budou se doplňovat."

- Konkrétně by po `dropna()` zbylo 2011 řádků z 3276. Ztráta by byla větší než zisk.
- Buňka zároveň ověřuje, že v datech nejsou záporné hodnoty ani pH mimo rozsah 0 až 14. Hodnoty jsou fyzikálně platné, takže není co vyhodit jako chybné měření.
- Tabulka porovnává míru chybění zvlášť u pitných a u nepitných vzorků. Rozdíl je do dvou procentních bodů.

**Proč se ta poslední kontrola dělá:** kdyby hodnoty chyběly převážně u jedné třídy, doplněné mediány by právě tuto třídu systematicky stahovaly ke středu a znevýhodnily ji. Protože chybění na třídě nezávisí, je doplnění přípustné a ovlivní obě třídy stejně.

**Když se zeptá na chytřejší imputaci:** zvažované byly `KNNImputer`, který doplní podle nejpodobnějších vzorků, a `IterativeImputer`, který chybějící hodnotu předpoví regresí z ostatních featur. Obojí bylo změřeno mimo notebook a nepomohlo. Důvod je jednoduchý: featury spolu skoro nekorelují, takže není z čeho hodnotu odhadovat.

---

## 1.2 Popis dat

Celá tato část je v práci instrumentální. Neslouží jako statistická analýza sama pro sebe, ale každý graf v ní ústí v jedno konkrétní rozhodnutí o předzpracování. Takhle se dá i uvést.

### Buňka 5: popisná statistika a šikmost

**Pojmy**

**Směrodatná odchylka**
Lidsky: průměrná vzdálenost hodnot od průměru, tedy jak moc jsou hodnoty rozházené.
Odborně: odmocnina z rozptylu.

**Šikmost (skewness)**
Lidsky: jestli má rozdělení delší ocas doprava nebo doleva.
Odborně: třetí standardizovaný moment. Nula znamená symetrické rozdělení.

> „Tabulka ukazuje rozsahy a tvar rozdělení jednotlivých featur. Podstatné jsou dvě věci: měřítka se liší o čtyři řády a rozdělení jsou skoro symetrická."

- Směrodatná odchylka jde od necelé jednotky u zákalu po tisíce u rozpuštěných látek. To je důvod pro standardizaci, protože logistická regrese by jinak přisoudila velkým číslům velký vliv.
- Absolutní šikmost nikde nepřesahuje 0,62. Rozdělení jsou tedy skoro symetrická, průměr a medián se liší jen o pár procent.
- Ze symetrie plynou dvě rozhodnutí: doplnění mediánem dá skoro totéž co průměrem a je bezpečnější, a standardizace průměrem a odchylkou je adekvátní.

### Buňky 6 a 7: histogramy a boxploty

**Pojmy**

**Histogram**
Lidsky: sloupcový graf toho, jak často se které hodnoty vyskytují.
Odborně: odhad rozdělení pravděpodobnosti rozdělením rozsahu na intervaly.

**Kvartil a IQR**
Lidsky: první kvartil je hodnota, pod kterou leží čtvrtina dat, třetí kvartil tři čtvrtiny. IQR je rozpětí prostředních 50 %.
Odborně: 25. a 75. percentil; IQR je jejich rozdíl.

**Odlehlá hodnota (outlier)**
Lidsky: hodnota daleko od zbytku dat.
Odborně: pozorování mimo rozsah daný pravidlem 1,5 násobku IQR od kvartilů.

> „Histogramy potvrzují symetrii, boxploty ukazují odlehlé hodnoty. Těch je asi 366 a leží u nich desetina řádků, ale žádná z nich není odstraněna."

- Důvod ponechání: všechny hodnoty jsou fyzikálně platné. Pravidlo 1,5 · IQR je konvence, ne důkaz o chybě měření.
- Odstranění by ubralo desetinu už tak slabých dat.
- Totéž platí pro osm extrémních hodnot pH pod 1 a nad 13. Leží ve fyzikálně platném rozsahu.

### Buňka 8: korelační heatmapa

**Pojmy**

**Korelace**
Lidsky: číslo mezi −1 a 1, které říká, jak dvě veličiny ladí dohromady. Nula znamená žádný lineární vztah.
Odborně: Pearsonův korelační koeficient, normovaná kovariance.

**Multikolinearita**
Lidsky: dvě featury říkají skoro totéž.
Odborně: silná lineární závislost mezi prediktory; u lineárních modelů znejišťuje odhad koeficientů.

![Korelace featur s cílem](img/01-korelace-s-cilem.png)

![Překryv tříd](img/02-prekryv-trid.png)

> „Heatmapa dává dvě odpovědi naráz. Mezi featurami navzájem je korelace zanedbatelná, takže žádná featura není redundantní a všech devět zůstane. A korelace featur s cílovou proměnnou je prakticky nulová, takže lineární vztah k pitnosti v datech neexistuje."

- Nejsilnější vazba mezi dvojicí featur je slabá, nejvyšší korelace s cílem nedosahuje ani 0,04. Pro srovnání, o vztahu se obvykle mluví od hodnot kolem 0,3.
- Protože multikolinearita neexistuje, nedává smysl redukce featur ani PCA. PCA by neměla co spojovat a komponenty by ztratily fyzikální význam, takže by znemožnila interpretaci důležitosti featur.
- Bodový graf ukazuje totéž názorně: obě třídy zabírají stejný prostor a nedá se mezi ně vést hranice.

**Pozor na formulaci:** nulová korelace vylučuje lineární vztah, ne vztah obecně. Proto se v práci zkouší i nelineární model. Ten opravdu najde o něco víc, ale pořád málo.

---

## 2. Příprava dat

### Buňka 9: rozdělení na trénovací a testovací sadu

**Pojmy**

**Trénovací a testovací sada**
Lidsky: na jedné části se model učí, druhá se schová a slouží až na závěrečnou zkoušku.
Odborně: disjunktní rozdělení dat; testovací sada slouží k nestrannému odhadu chyby na nových datech.

**Stratifikace**
Lidsky: rozdělení, které v obou částech zachová stejný poměr tříd jako v celku.
Odborně: dělení po vrstvách daných třídou, takže zastoupení tříd zůstane ve všech částech shodné.

**Data leakage**
Lidsky: do tréninku se nechtěně dostane informace z testu, a výsledek pak vypadá líp, než jaký doopravdy je.
Odborně: únik informace z testovací sady do procesu učení; testovací skóre pak chybu systematicky nadhodnocuje.

![Pipeline a leakage](img/09-pipeline-a-leakage.png)

> „Data se dělí v poměru 80 ku 20 se stratifikací, a je to úplně první krok se samotnými daty. Vše, co se z dat počítá, tedy medián pro doplnění a průměr s odchylkou pro škálování, musí vzniknout až potom a jen z trénovací části."

- Vznikne 2620 trénovacích a 656 testovacích vzorků, podíl pitných je v obou částech shodný s celkem.
- Bez `stratify=y` by se poměr tříd mezi částmi náhodně rozešel a metriky menšinové třídy by kolísaly podle toho, jak split zrovna dopadl.
- Zvažované 75 ku 25 a 70 ku 30 by zvětšily testovací sadu na úkor tréninku, což je u slabého signálu nevýhodné.
- Prozkoumání dat v sekci 1 proběhlo na celém datasetu, a to je v pořádku, protože z něj nevzešlo žádné číslo, které by šlo do modelu. Šlo jen o pohled.

**Když se zeptá, kde přesně by leakage vznikl:** ve třech místech. Přes předzpracování, kdyby se medián nebo parametry škálování počítaly z celého datasetu. Přes výběr modelu, kdyby se hyperparametry vybíraly podle testovací sady. A přes cílovou proměnnou, kdyby některá featura byla odvozená z labelu, což zde nehrozí, protože všech devět featur je fyzikální měření.

### Buňka 10: kontrola mediánů

> „Tahle buňka jen ukazuje, že medián spočítaný z trénovací sady se od mediánu z celého datasetu liší zanedbatelně."

- Slouží jako doklad, že split o data nepřipravil.
- Podstatný dovětek: zjistit to jde až z testovacích dat, která model znát nesmí. Proto je to kontrola pro člověka, ne krok, ze kterého by model něco získal.

### Buňka 11: pipeline

**Pojmy**

**Pipeline**
Lidsky: zřetězení kroků do jednoho objektu, který se chová jako jeden model.
Odborně: `sklearn.pipeline.Pipeline` volá `fit` a `transform` postupně přes všechny kroky; poslední krok je odhadovač.

**`fit` a `transform`**
Lidsky: `fit` si z dat spočítá, co potřebuje, `transform` to pak na data použije.
Odborně: `fit` odhadne parametry transformace, `transform` je aplikuje. Trénovací sada projde `fit_transform`, testovací pouze `transform`.

**Standardizace (z-score)**
Lidsky: přepočet sloupce tak, aby měl průměr nula a odchylku jedna, tedy aby se všechny featury měřily ve stejných jednotkách.
Odborně: lineární transformace odečtením průměru a dělením směrodatnou odchylkou.

**Vzorec, který se má umět: standardizace**

$$z_i = \frac{x_i - \mu_i}{\sigma_i}$$

| Symbol | Význam |
|---|---|
| $x_i$ | původní hodnota v $i$-tém sloupci |
| $\mu_i$ | průměr $i$-tého sloupce, spočítaný **jen z trénovací sady** |
| $\sigma_i$ | směrodatná odchylka téhož sloupce, také jen z trénovací sady |
| $z_i$ | výsledná standardizovaná hodnota, bezrozměrná |

Věta k vzorci: převede sloupec na nulový průměr a jednotkový rozptyl. Parametry se počítají výhradně z trénovací sady, jinak vzniká leakage.

> „Pipeline má tři kroky: doplnění mediánem, standardizaci a model. Fituje se jako celek jen na trénovací sadě a při cross-validaci se fituje znovu v každém foldu, takže medián i parametry škálování vznikají pokaždé jen z příslušné trénovací části."

- Druhý důvod pro pipeline: oba modely dostanou identicky zpracovaná data, takže rozdíl mezi jejich výsledky jde připsat modelu, ne přípravě.
- `ColumnTransformer` není potřeba, protože všech devět featur je numerických a prochází stejným zpracováním.
- Kontrolní výstup buňky: trénovací sada má po zpracování přesně nulový průměr a jednotkovou odchylku, testovací se lehce odchyluje. Právě tahle odchylka je důkaz, že se testovací data na výpočtu nepodílela.
- Škáluje se i pro náhodný les, i když ho nepotřebuje. Strom porovnává hodnoty uvnitř jednoho sloupce s prahem a standardizace je monotónní transformace, která pořadí hodnot nemění, takže prahy jsou před i po ní ekvivalentní. Jednotná pipeline je jednodušší než dvě větve.

**Když se zeptá, proč medián a ne průměr:** medián je odolný vůči extrémním hodnotám. Zde jsou rozdělení skoro symetrická, takže obojí dá skoro totéž, ale medián je bezpečnější volba.

**Když se zeptá na cenu imputace:** doplněné hodnoty mají nulovou odchylku od středu, takže rozptyl sloupce klesne. U síranů, kde chybí skoro čtvrtina hodnot, klesne zhruba o čtvrtinu a v histogramu vznikne umělý vrchol na mediánu. Je to přiznaná cena za zachování 38,61 % řádků.

---

## 3. Modely a tuning

### Buňka 12: cross-validace a hodnotící funkce

**Pojmy**

**Cross-validace (křížová validace)**
Lidsky: data se rozdělí na pět dílů, model se pětkrát natrénuje vždy na čtyřech a vyzkouší na tom pátém, a výsledky se zprůměrují.
Odborně: $K$-násobná validace; každý vzorek je právě jednou ve validační části, výsledkem je průměr $K$ skóre.

**Fold**
Lidsky: jeden z těch dílů.
Odborně: jedna z $K$ disjunktních částí, na které se data dělí.

**`StratifiedKFold`**
Lidsky: dělení na foldy, které v každém foldu udrží poměr tříd.
Odborně: stratifikovaná varianta $K$-násobné validace.

**Hyperparametr**
Lidsky: nastavení modelu, které se nedá naučit z dat a musí se zvolit předem.
Odborně: parametr algoritmu učení, na rozdíl od parametrů modelu, které vzniknou při `fit`.

![Cross-validace](img/10-kfold.png)

> „Modely se porovnávají pětinásobnou stratifikovanou cross-validací na trénovací sadě. Testovací sada zůstává celou tuhle sekci nedotčená."

- Proč ne jeden holdout: jediné rozdělení dá skóre, které silně závisí na tom, které vzorky náhodou padly kam. Průměr z pěti běhů má menší rozptyl.
- Proč pět a ne deset: pět je standardní kompromis. Deset by u tuningu znamenalo 300 fitů místo 150 a při slabém signálu by výsledek nezměnilo.
- Proč stratifikace: bez ní by v jednotlivých foldech kolísal poměr tříd a s ním i metriky menšinové třídy.
- `shuffle=True` s pevným seedem navíc rozbije případné uspořádání dat podle pořadí v souboru.
- Funkce `evaluate_cv` vrací pro model slovník s F1, accuracy, precision, recall, ROC-AUC a časem fitu. Díky ní má každý řádek souhrnné tabulky stejný obsah.

**Zásadní detail:** do cross-validace vstupuje celá pipeline, ne jen model. Kdyby se imputace a škálování udělaly jednou předem, obsahoval by každý validační fold informaci ze zbytku dat, a to je leakage.

### Buňka 13: referenční podlaha a baseline

**Pojmy**

**`DummyClassifier`**
Lidsky: klasifikátor, který se nic neučí a jen pořád opakuje nejčastější odpověď.
Odborně: triviální odhadovač; se strategií `most_frequent` predikuje vždy většinovou třídu.

**Baseline**
Lidsky: jednoduchý model, se kterým se srovnává ten složitější.
Odborně: referenční model, jehož překonání je podmínkou pro to, aby složitější model dával smysl.

> „V porovnání jsou dvě referenční hodnoty. `DummyClassifier` je podlaha, která se nic neučí, a logistická regrese je baseline, tedy nejjednodušší rozumný model pro binární klasifikaci."

- Podlaha vždycky predikuje nepitnou vodu, takže má accuracy 61 % a F1 nula. Není to model k porovnání, je to měřítko.
- Bez podlahy vypadá 64 % accuracy jako slušný výsledek. S podlahou je vidět, že přínos modelu jsou asi tři procentní body.
- Logistická regrese zůstává na výchozím nastavení, zvýšený je jen `max_iter` na 1000, protože při výchozích sto iteracích solver nezkonvergoval a vypisoval varování.

**Proč se baseline neladila:** vyladěná baseline by zakryla přesně to, co má ukázat, tedy že lineární model na těchto datech selhává.

---

### Jak funguje logistická regrese

**Pojmy**

**Váha (koeficient)**
Lidsky: číslo, které říká, jak moc a kterým směrem daná featura tlačí rozhodnutí.
Odborně: parametr lineárního modelu u příslušné featury.

**Bias (posun, intercept)**
Lidsky: základní nastavení modelu, když jsou všechny featury průměrné.
Odborně: absolutní člen lineární kombinace.

**Skóre (logit)**
Lidsky: jedno číslo, které z devíti featur vznikne a může být jakkoli velké nebo malé.
Odborně: hodnota $z = w^Tx + b$, lineární kombinace featur; logaritmus poměru šancí.

**Sigmoida**
Lidsky: esovitá funkce, která libovolné číslo zmáčkne do intervalu mezi 0 a 1, aby z něj šla udělat pravděpodobnost.
Odborně: logistická funkce, inverzní k logitu.

**Ztrátová funkce**
Lidsky: číslo měřící, jak moc se model plete. Učení znamená hledat parametry, které ho zmenší.
Odborně: kritérium optimalizace; zde log-loss, tedy záporná logaritmovaná věrohodnost.

**Rozhodovací práh**
Lidsky: hranice, od které se predikovaná pravděpodobnost překlopí v odpověď „pitná".
Odborně: hodnota $\tau$, pro kterou platí $\hat y = 1 \iff \hat p \geq \tau$. Zde 0,5.

![Schéma logistické regrese](img/03-schema-logisticke-regrese.png)

> „Logistická regrese je lineární klasifikátor. Vezme devět hodnot featur, každou vynásobí naučenou váhou, sečte je a přičte posun. Vznikne jedno skóre, které projde sigmoidou, čímž se z něj stane pravděpodobnost, a ta se pak porovná s prahem 0,5."

Mechanismus ve čtyřech krocích, přesně tak, jak se dá odvyprávět:

1. **Vážený součet.** Ke každé featuře patří jedna váha. Součin hodnot a vah se sečte a přičte se posun. Výsledek je skóre kdekoli na reálné ose.
2. **Zmáčknutí do pravděpodobnosti.** Skóre projde sigmoidou. Velmi záporné skóre dá pravděpodobnost blízkou nule, velmi kladné blízkou jedné, nulové skóre dá přesně 0,5.
3. **Učení vah.** Váhy se hledají tak, aby model dával vysokou pravděpodobnost skutečně pitným vzorkům a nízkou nepitným. Hledání je iterativní, protože pro váhy neexistuje uzavřený vzorec.
4. **Rozhodnutí.** Pravděpodobnost se prahuje na 0,5, což odpovídá skóre nula.

**Geometricky** model rozděluje prostor featur rovnou nadrovinou. V devíti rozměrech je to osmirozměrná plocha, ve dvou rozměrech by to byla přímka. Na jedné straně je pitná voda, na druhé nepitná. Odtud plyne i omezení: pokud jsou třídy oddělitelné jen zakřivenou hranicí nebo podmínkou typu „vysoké pH a zároveň nízká tvrdost", lineární model to nenajde.

**Vzorec, který se má umět: sigmoida**

$$\sigma(z) = \frac{1}{1+e^{-z}}$$

| Symbol | Význam |
|---|---|
| $\sigma$ | název funkce, malé řecké sigma. Není to proměnná. |
| $z$ | vstup, jedno reálné číslo. V modelu skóre $z = w^Tx + b$. |
| $e$ | Eulerovo číslo, přibližně 2,718, základ přirozeného logaritmu |
| $e^{-z}$ | pro velké kladné $z$ blízké nule, pro velké záporné $z$ velmi velké |
| $\sigma(z)$ | výstup, číslo mezi 0 a 1, interpretovaný jako pravděpodobnost |

Vlastnosti, které se hodí vyjmenovat: obor hodnot je otevřený interval od 0 do 1, $\sigma(0) = 0{,}5$, pro $z$ jdoucí do plus nekonečna jde k jedné a do minus nekonečna k nule, platí symetrie $\sigma(-z) = 1 - \sigma(z)$ a křivka je nejstrmější v nule.

**Vzorec, který se má umět: log-loss**

$$J = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i\ln\hat p_i + (1-y_i)\ln(1-\hat p_i)\Big]$$

| Symbol | Význam |
|---|---|
| $J$ | hodnota ztráty, jedno kladné číslo. Čím menší, tím lépe model sedí. |
| $n$ | počet trénovacích vzorků |
| $i$ | index vzorku, sčítá se přes všechny |
| $y_i$ | skutečný label $i$-tého vzorku, 0 nebo 1 |
| $\hat p_i$ | pravděpodobnost pitnosti, kterou model tomu vzorku přiřadil. Stříška značí odhad modelu. |
| $\ln$ | přirozený logaritmus |
| $-\frac{1}{n}$ | minus dělá ztrátu kladnou, dělení $n$ ji zprůměruje na jeden vzorek |

Jak vzorec číst: pro vzorek s $y_i = 1$ je druhý sčítanec nulový a zbyde $-\ln \hat p_i$, tedy nula při jisté správné predikci a nekonečno při jisté chybné. Pro $y_i = 0$ je to zrcadlově naopak. Model je tedy tvrdě trestán za sebejisté omyly, což ho vede k opatrným pravděpodobnostem kolem 0,5, když ve featurách žádný signál není.

Proč logaritmus: součin tisíců čísel menších než jedna by v počítači podtekl na nulu, součet ne, a součet se navíc snáz derivuje. Logaritmus je rostoucí funkce, takže maximum věrohodnosti nastává při stejných parametrech jako minimum log-lossu.

Nejčastější chyba: vynechané minus. Bez něj by se funkce maximalizovala místo minimalizace.

**Co se stalo konkrétně v této práci**

![Sigmoida](img/04-sigmoida.png)

- Model se naučil váhy s absolutní hodnotou nejvýše 0,06 a posun −0,4477.
- Data jsou standardizovaná, takže průměrný vzorek má všechny featury nulové a jeho skóre se rovná posunu. Po dosazení do sigmoidy vyjde 0,390, což je přesně podíl pitných vzorků v datech.
- Jinými slovy: model se naučil apriorní pravděpodobnost a featury s ní pohnou jen nepatrně.
- Aby predikce překročila práh 0,5, muselo by skóre překonat 0,4477. Při největší váze 0,06 by to vyžadovalo hodnoty featur řádově sedm směrodatných odchylek od průměru, což se v datech nevyskytuje.
- Nejvyšší dosažená pravděpodobnost je 0,48. Ani jeden vzorek tedy práh nepřekročí, model predikuje samé nuly a chová se identicky jako referenční podlaha. Odtud nulová precision, nulový recall a nulové F1.

**Když se zeptá, jestli je model špatný:** není špatně natrénovaný, dělá přesně to, co má. Když ve featurách není lineární signál, je pro log-loss nejvýhodnější predikovat prevalenci u všech vzorků. Nulové F1 způsobilo výchozí nastavení bez vah tříd. Mimo notebook bylo změřeno, že s `class_weight='balanced'` dosáhne stejný model F1 asi 0,42.

---

### Buňka 14: náhodný les a hledání hyperparametrů

**Pojmy**

**Rozhodovací strom**
Lidsky: model, který se ptá na sérii jednoduchých otázek typu „je síranů míň než 259?" a podle odpovědí vzorek postupně zařazuje.
Odborně: model dělící prostor featur postupnými řezy rovnoběžnými s osami.

**Uzel, list, hloubka**
Lidsky: uzel je jedna otázka, list je konec větve, kde už se odpovídá, hloubka je počet otázek na cestě.
Odborně: vnitřní uzel obsahuje podmínku dělení, list rozdělení tříd, hloubka je délka nejdelší cesty od kořene.

**Impurita (nečistota)**
Lidsky: míra toho, jak je skupina vzorků promíchaná. Nula znamená, že jsou všechny stejné třídy.
Odborně: funkce rozdělení tříd v uzlu, maximální při rovnoměrném zastoupení.

**Informační zisk**
Lidsky: o kolik se skupiny po rozdělení zpřehlední oproti tomu, jak promíchané byly předtím.
Odborně: rozdíl impurity rodiče a váženého průměru impurit potomků.

**Ensemble (soubor modelů)**
Lidsky: víc modelů dohromady, jejichž odpovědi se spojí do jedné.
Odborně: kombinace více odhadovačů; zde bagging.

**Bootstrap**
Lidsky: z dat se losuje stejně velký výběr, ale s vracením, takže některé vzorky padnou vícekrát a jiné vůbec.
Odborně: náhodný výběr s vracením o velikosti původního souboru.

**Zkreslení a rozptyl (bias a variance)**
Lidsky: zkreslení je chyba z toho, že je model moc jednoduchý. Rozptyl je to, jak moc se model mění, když se mu trochu změní trénovací data.
Odborně: dva členy rozkladu očekávané chyby; třetím je neredukovatelný šum.

![Nejlepší dělení](img/07-deleni-stromu.png)

**Jak strom funguje, v pěti krocích**

1. **Start.** V kořeni jsou všechna trénovací data smíchaná v poměru 61 ku 39. Množina je skoro maximálně nesourodá.
2. **Hledání dělení.** Algoritmus vyzkouší všechny featury a u každé všechny smysluplné prahy. Pro každou dvojici spočítá, o kolik by se obě vzniklé skupiny staly sourodějšími než rodičovská množina.
3. **Výběr.** Vybere dělení s největším informačním ziskem a data rozdělí na dvě větve.
4. **Rekurze.** Totéž zopakuje uvnitř každé větve, dokud nenarazí na zastavovací podmínku, tedy čistou množinu, maximální hloubku nebo příliš málo vzorků v uzlu.
5. **Predikce.** V každém listu je uložený poměr tříd. Nový vzorek propadne stromem podle podmínek do listu a poměr tříd toho listu je jeho predikovaná pravděpodobnost.

Dvě vlastnosti, které je vhodné zmínit: stavba je **hladová**, protože se v každém uzlu vybírá lokálně nejlepší dělení bez ohledu na to, co se stane o dvě patra níž, a strom má **vysoký rozptyl**, protože malá změna trénovacích dat může vést ke zcela jinému stromu.

**Vzorec, který se má umět: entropie**

$$I_H(m) = -\sum_{i=1}^{c} p(i|m)\log_2\big(p(i|m)\big)$$

| Symbol | Význam |
|---|---|
| $I_H(m)$ | entropie uzlu $m$, v bitech |
| $m$ | uzel, tedy množina vzorků, které do něj propadly |
| $c$ | počet tříd, zde 2 |
| $i$ | index třídy, sčítá se přes všechny třídy |
| $p(i \mid m)$ | podíl vzorků třídy $i$ v uzlu $m$ |
| $\log_2$ | logaritmus o základu 2, proto vychází jednotka bit |
| znaménko minus | logaritmus čísla menšího než 1 je záporný, minus dělá entropii kladnou |

Věta k vzorci: střední množství informace potřebné k určení třídy náhodně vybraného vzorku z uzlu. Maximální je při rovnoměrném zastoupení tříd, pro dvě třídy 1 bit, a nulová u stejnorodé množiny. Konvence: pro nulový podíl se bere příslušný sčítanec jako nula.

**Vzorec, který se má umět: Gini impurita**

$$I_G(m) = 1 - \sum_{i=1}^{c} p(i|m)^2 = \sum_{i=1}^{c} p(i|m)\big(1-p(i|m)\big)$$

| Symbol | Význam |
|---|---|
| $I_G(m)$ | Gini impurita uzlu $m$, bezrozměrná |
| ostatní symboly | stejné jako u entropie |

Věta k vzorci: pravděpodobnost, že vzorek bude zařazen chybně, kdyby se mu třída losovala podle rozdělení v uzlu. Obě podoby vzorce jsou totožné, protože součet podílů tříd je jedna. Pro dvě třídy vyjde $2p(1-p)$ s maximem 0,5.

Gini je výchozí kritérium v `RandomForestClassifier`, entropie je volitelná alternativa. Dávají velmi podobné stromy.

**Vzorec, který se má umět: informační zisk**

$$IG(D_p, f, \nu_f) = I(D_p) - \frac{\#D_{p,L}}{\#D_p}I(D_{p,L}) - \frac{\#D_{p,R}}{\#D_p}I(D_{p,R})$$

| Symbol | Význam |
|---|---|
| $IG$ | informační zisk daného dělení |
| $D_p$ | rodičovský uzel, tedy množina před rozdělením |
| $f$ | featura, podle které se dělí |
| $\nu_f$ | prahová hodnota dělení |
| $D_{p,L}$, $D_{p,R}$ | levý a pravý potomek |
| $\#D$ | počet prvků množiny $D$ |
| $I(\cdot)$ | zvolená míra impurity, entropie nebo Gini |
| zlomky | váhy podle počtu prvků v potomcích |

Věta k vzorci: o kolik dělení sníží nečistotu. Strom vybírá dělení, které tento zisk maximalizuje. Zlomky jsou podstatné, protože bez nich by algoritmus preferoval odříznutí jediného čistého vzorku, přestože by zbytek dat zůstal stejně promíchaný. Zapomenuté vážení je nejčastější chyba u tohoto vzorce.

![Nečistota](img/06-impurita.png)

**Co se stalo konkrétně v této práci.** Nejlepší jediné dělení, jaké v trénovacích datech existuje, je `Sulfate <= 258,97`. Levá větev obsahuje 70 vzorků, ze kterých jsou tři čtvrtiny pitné, pravá větev zbylých 2550 vzorků s poměrem skoro stejným jako v kořeni. Informační zisk je 0,0068 z výchozí nečistoty 0,4758, tedy zhruba jedno procento. Nejsilnější pravidlo v datech odděluje drobnou kapsu a jinak nechá poměr tříd beze změny. Tohle je nejpřímější důkaz slabého signálu, jaký lze předvést.

**Jak funguje náhodný les**

![Schéma lesa](img/08-schema-lesa.png)

Základní myšlenka: více hlav víc ví. Průměr mnoha odhadů kolísá míň než jeden odhad.

1. **Různá data pro každý strom.** Z trénovací sady se losováním s vracením vytvoří 400 výběrů stejné velikosti. Každý strom tak vidí trochu jinou verzi dat.
2. **Různé featury při každém dělení.** V každém uzlu se uvažují jen tři z devíti featur. To brání tomu, aby všechny stromy začínaly stejným nejsilnějším dělením.
3. **Stromy rostou hluboko.** Jednotlivě přeučují, a to nevadí.
4. **Průměrování.** Predikované pravděpodobnosti všech stromů se zprůměrují a teprve výsledek se prahuje.

**Proč to funguje:** jednotlivý hluboký strom má nízké zkreslení, protože dokáže zachytit složitou strukturu, a vysoký rozptyl, protože kolísá podle konkrétních dat. Průměrování rozptyl snižuje a zkreslení zůstává nízké, protože se průměrují stejně stavěné modely.

**Zásadní detail, na kterém se pozná porozumění:** stromy nejsou nezávislé, učí se na překrývajících se datech. Čím jsou si podobnější, tím míň průměrování pomůže, a přidávání dalších stromů naráží na strop daný korelací mezi nimi. Jediná cesta níž je snížit tu korelaci, a přesně k tomu slouží losování featur při každém dělení. Bez toho by šlo jen o obyčejný bagging.

**Out-of-bag chyba jako bonus zdarma:** protože se losuje s vracením, každý strom nevidí zhruba 37 % vzorků. Pro každý vzorek se dá predikce udělat jen ze stromů, které ho v tréninku neměly, a porovnat se skutečností. Vznikne odhad chyby na neznámých datech, aniž by bylo potřeba oddělovat další validační sadu. Zde vychází 0,651 proti testovací accuracy 0,642, což potvrzuje, že model nepřeučuje nad rámec očekávání.

**Co se stalo konkrétně v této práci:** les má 400 stromů, průměrně 21 pater a 155 listů na strom. Predikované pravděpodobnosti se drží v pásmu zhruba 0,20 až 0,87 a nikdy nedosáhnou krajů, protože průměr 400 čísel z listů s nejméně osmi vzorky extrémy vyhladí. Model si tedy není jistý u žádného vzorku.

**Tuning hyperparametrů**

**Pojmy**

**Grid search a random search**
Lidsky: mřížka zkusí všechny kombinace nastavení, náhodné hledání jich vylosuje jen několik.
Odborně: vyčerpávající prohledání kartézského součinu hodnot proti náhodnému vzorkování z prostoru hyperparametrů.

**Váhy tříd**
Lidsky: chyba na méně časté třídě se počítá jako závažnější.
Odborně: násobek u sčítance ve ztrátové funkci, respektive vážené četnosti tříd při výpočtu impurity.

![Mřížka proti losování](img/14-grid-vs-random.png)

> „Tuning běží přes `RandomizedSearchCV`, který vylosuje 30 kombinací z prostoru šesti hyperparametrů a každou ohodnotí toutéž pětinásobnou cross-validací. Optimalizuje se přímo F1."

- Úplná mřížka by měla 1920 kombinací, tedy 9600 fitů a při 1,4 sekundy na fit skoro čtyři hodiny. Náhodné losování znamená 150 fitů a asi půl minuty.
- Proč losování stačí: pravděpodobnost, že alespoň jedno z 30 losování trefí nejlepších pět procent prostoru, je zhruba 0,79. Tahle pravděpodobnost nezávisí na počtu dimenzí, zatímco velikost mřížky s dimenzí roste exponenciálně.
- Druhý argument je na obrázku: když na výsledku reálně záleží jen několika hyperparametrům, mřížka opakovaně zkouší tytéž hodnoty toho důležitého. Losování vyzkouší 30 různých hodnot každého z nich.
- Prefix `model__` v názvech parametrů adresuje krok pipeline pojmenovaný `model`, dvojité podtržítko odděluje krok a parametr.
- Ladí se šest věcí: počet stromů, maximální hloubka, minimum vzorků pro dělení uzlu, minimum vzorků v listu, počet featur zvažovaných při dělení a váhy tříd.

**Nalezené optimum:** 400 stromů, neomezená hloubka, minimální velikost listu 8, `max_features='log2'` a vážení tříd.

**Vzorec, který stačí umět vysvětlit: váhy tříd**

$$w_k = \frac{n}{K \cdot n_k}$$

| Symbol | Význam |
|---|---|
| $w_k$ | váha třídy $k$ |
| $n$ | počet trénovacích vzorků, zde 2620 |
| $K$ | počet tříd, zde 2 |
| $n_k$ | počet vzorků třídy $k$ |

Po dosazení vyjde váha nepitné třídy 0,820 a pitné 1,282, tedy poměr zhruba 1,56. Chyba na pitném vzorku váží víc než chyba na nepitném.

Užitečný postřeh: vážení tříd v tomto poměru odpovídá přibližně posunu rozhodovacího prahu na hodnotu 0,390, tedy na prevalenci pozitivní třídy. Nedělá to tedy nic magického, jen posouvá práh.

**Když se zeptá, proč `max_depth=None` spolu s `min_samples_leaf=8` není protimluv:** neomezená hloubka dovolí stromu jít hluboko tam, kde jsou data hustá, a minimální velikost listu zaručí, že žádný list nestojí na jednom nebo dvou vzorcích. Stromy se zastavily samy v průměrné hloubce 21.

**Když se zeptá na `max_features='log2'`:** pro devět featur dává dolní celá část odmocniny i dvojkového logaritmu shodně tři. `'sqrt'` a `'log2'` jsou tedy zde totožné a tuning mezi nimi rozlišit nemohl.

### Buňka 15: souhrnná tabulka cross-validace

> „Tabulka má čtyři řádky: podlahu, logistickou regresi, les s výchozím nastavením a les po tuningu. Řádek s výchozím lesem je tam proto, aby bylo vidět, co samotný tuning přinesl."

- Podlaha a logistická regrese dopadají shodně, obojí F1 nula a accuracy 61 %. Lineární hranice mezi třídami v datech není.
- Logistická regrese má v cross-validaci dokonce ROC-AUC pod 0,5, tedy pod úrovní náhodného hádání. Při korelacích s cílem pod 0,03 nemá model co zachytit a naučí se šum trénovacích dat, který se na validačních foldech obrátí. Kolísání kolem 0,5 oběma směry je přesně to, co se u modelu bez signálu čeká.
- Les s výchozím nastavením má F1 0,453, tuning ho zvedne na 0,559, tedy o 0,106.
- Accuracy přitom lehce klesla. Za to může vážení tříd: recall vzrostl výrazně, precision klesla mírně, a F1 jako harmonický průměr na tom vydělal. Je to učebnicová výměna a stojí za to ji takhle pojmenovat.
- Zlepšení je zaplacené časem. Fit lesa v jednom foldu trvá zhruba 1,4 sekundy proti pěti milisekundám u logistické regrese.

**Do finálního porovnání na testu jde jen vyladěný les.** Les s výchozím nastavením sloužil jen k doložení přínosu tuningu, kandidátem na finální model nebyl.

---

## 4. Porovnání a analýza chyb

### Buňka 16: vyhodnocení na testovací sadě

**Pojmy**

**Matice záměn (confusion matrix)**
Lidsky: tabulka čtyř čísel, která říká, kolikrát model trefil a kolikrát se spletl kterým směrem.
Odborně: kontingenční tabulka skutečných a predikovaných tříd.

**TP, TN, FP, FN**
Lidsky: TP je pitná správně označená za pitnou, TN nepitná správně za nepitnou, FP falešný poplach, FN přehlédnutí.
Odborně: true positive, true negative, false positive, false negative.

**Accuracy**
Lidsky: podíl všech správných rozhodnutí.
Odborně: $(TP+TN)/(P+N)$.

**Precision (PPV)**
Lidsky: z toho, co model označil za pitné, kolik jich pitných opravdu bylo.
Odborně: $TP/(TP+FP)$.

**Recall (senzitivita, TPR)**
Lidsky: ze skutečně pitných vzorků kolik jich model našel.
Odborně: $TP/(TP+FN)$.

**F1 skóre**
Lidsky: jedno číslo, které spojí precision a recall tak, že stačí jednu z nich pokazit a F1 spadne.
Odborně: harmonický průměr precision a recall.

**ROC křivka a AUC**
Lidsky: křivka ukazuje, co se děje s poměrem zásahů a falešných poplachů, když se posouvá práh. AUC je plocha pod ní.
Odborně: závislost TPR na FPR přes všechny prahy; AUC je pravděpodobnost, že náhodný pozitivní vzorek dostane vyšší skóre než náhodný negativní.

![Matice záměn ve dvou orientacích](img/11-matice-zamen.png)

**Vzorec, který se má umět: šest metrik z matice záměn**

$$TPR = \frac{TP}{P} = \frac{TP}{TP+FN} \qquad TNR = \frac{TN}{N} = \frac{TN}{TN+FP} \qquad FPR = \frac{FP}{N} = 1 - TNR$$

$$ACC = \frac{TP+TN}{P+N} \qquad PPV = \frac{TP}{TP+FP} \qquad Prevalence = \frac{P}{P+N}$$

| Symbol | Význam |
|---|---|
| $TP$ | počet pitných vzorků, které model označil za pitné |
| $TN$ | počet nepitných, které označil za nepitné |
| $FP$ | počet nepitných, které označil za pitné, tedy falešné poplachy |
| $FN$ | počet pitných, které označil za nepitné, tedy přehlédnutí |
| $P$ | počet skutečně pozitivních vzorků, $P = TP + FN$ |
| $N$ | počet skutečně negativních vzorků, $N = TN + FP$ |
| $TPR$ | senzitivita neboli recall |
| $TNR$ | specificita |
| $FPR$ | podíl falešných poplachů mezi negativními |
| $ACC$ | accuracy |
| $PPV$ | precision |

![Precision proti recall](img/12-metriky-z-matice.png)

Rozdíl precision a recall, na který se ptají nejčastěji: **precision má ve jmenovateli predikce modelu, recall má ve jmenovateli skutečnost.** Na obrázku je to sloupec proti řádku.

**Vzorec, který se má umět: F1**

$$F_1 = 2\cdot\frac{PPV \cdot TPR}{PPV + TPR} = \frac{2\,TP}{2\,TP + FP + FN}$$

| Symbol | Význam |
|---|---|
| $F_1$ | výsledné skóre mezi 0 a 1 |
| $PPV$ | precision |
| $TPR$ | recall |
| dvojka v čitateli | plyne z definice harmonického průměru dvou čísel; její vynechání je nejčastější chyba |

Obě podoby dávají totéž, druhá je rychlejší, když jsou po ruce čísla z matice záměn.

**Proč harmonický průměr a ne obyčejný:** harmonický průměr je tažen dolů tou menší z obou hodnot, a pokud je jedna nulová, je nulový celý. Model s precision 1,0 a recall 0,0 by u aritmetického průměru dostal 0,5 a metrika by ho pochválila. Harmonický dá nulu a odhalí ho. Přesně proto je F1 hlavní metrikou této práce: odhalí model, který menšinovou třídu ignoruje, což accuracy neudělá.

> „Vyhodnocení běží na testovací sadě, která se dosud nepoužila, a měří se u něj i čas trénování a čas predikce. Vyladěný les má F1 0,517 a accuracy 0,642 proti podlaze 0,610."

- Proti cross-validaci je F1 na testu nižší o 0,042. To se čeká: hyperparametry byly vybrány podle CV skóre, takže je mírně optimistické. Vybírá se maximum z třiceti zašuměných odhadů a maximum ze zašuměných odhadů systematicky přeceňuje. Testovací sada byla použita jednou a jen k měření, takže její výsledek je nestranný.
- Logistická regrese na testu neoznačí za pitný ani jeden vzorek. Všech 400 nepitných klasifikuje správně a všech 256 pitných chybně.
- Přesto má ROC-AUC 0,548, tedy nad náhodou. Pořadí vzorků podle predikované pravděpodobnosti tedy slabou informaci nese, jenže práh 0,5 nepřekročí žádná predikce. AUC hodnotí seřazení, F1 hodnotí tvrdé rozhodnutí při daném prahu. Neodporuje si to, měří to dvě různé věci.
- Časy: trénování lesa 1,7 sekundy a predikce 656 vzorků 36 milisekund, u logistické regrese pět milisekund a jedna milisekunda. Les je zhruba 340krát pomalejší v tréninku a za to nabízí F1 0,517 proti nule.

![ROC křivky](img/13-roc.png)

**K AUC stačí umět říct slovy:** je to pravděpodobnost, že náhodně vybraný pozitivní vzorek dostane od modelu vyšší predikovanou pravděpodobnost než náhodně vybraný negativní. Nezávisí na zvoleném prahu ani na prevalenci, protože stojí na TPR a FPR. Hodnota 0,5 je náhoda, 1,0 dokonalé seřazení a hodnota pod 0,5 znamená obrácené seřazení.

### Buňka 17: matice záměn obou modelů

> „Vlevo je logistická regrese, která má celý pravý sloupec nulový, protože nikdy neřekne pitná. Vpravo je les, který 295 nepitných určí správně, u 105 vyhlásí falešný poplach, 130 pitných přehlédne a 126 najde."

- Chybných predikcí je 235 z 656, tedy zhruba 36 %.
- Rozdělení chyb je poučné: falešných poplachů a přehlédnutí je zhruba srovnatelně, model tedy nemá výraznou zaujatost k jedné straně.
- Pozor na orientaci: `sklearn` má v řádcích realitu a ve sloupcích predikci, materiály kurzu to mají otočeně. Obě tabulky nesou stejnou informaci. Když padne dotaz u tabule, kreslí se orientace z materiálů a doplní se poznámka, že knihovna vrací transponovanou.

### Buňka 18: rozložení predikovaných pravděpodobností

![Rozsahy predikcí](img/05-rozsahy-predikci.png)

> „Tenhle graf ukazuje, jak jistý si model je. Predikované pravděpodobnosti se drží v pásmu zhruba od 0,20 do 0,87 a nedosáhnou krajů, takže model nedává jistou predikci u žádného vzorku."

- V pásmu kolem prahu, tedy od 0,4 do 0,6, leží 379 z 656 vzorků a jejich chybovost je 42,7 %. To je blízko házení mincí.
- Mimo toto pásmo je chybovost 26,4 %. Model tedy nechybuje náhodně, chybuje tam, kde se rozhoduje těsně. To je typické chování modelu bez signálu.
- Proč jsou predikce stažené ke středu: průměruje se 400 čísel z listů, ve kterých je nejméně osm vzorků. Extrémy se tím vyhladí.
- Odborně se tomu říká, že náhodný les není kalibrovaný. Kalibrovaný model je takový, u kterého mezi vzorky s predikcí kolem 0,7 je skutečně asi 70 % pozitivních. Logistická regrese kalibrovaná ze své podstaty je, protože přímo minimalizuje log-loss.

**Když se zeptá na posun prahu:** změřeno bylo, že práh 0,44 by zvedl testovací F1 z 0,517 na 0,537, ale accuracy by klesla na 0,553, tedy pod referenční podlahu, a precision by spadla na 0,451. Model by hlásil pitnou vodu u dvou třetin vzorků. Zisk 0,02 v F1 za takovou ztrátu nedává smysl, proto práh zůstal na 0,5.

### Buňka 19: důležitost featur

**Pojmy**

**Důležitost featury (MDI)**
Lidsky: o co se model při rozhodování opírá nejvíc.
Odborně: součet váženého poklesu impurity přes všechny uzly, které dělí podle dané featury, zprůměrovaný přes stromy a normovaný na součet 1.

> „Graf ukazuje, o které featury se les opírá. Podstatné je, že se hodnoty drží blízko rovnoměrnému rozdělení, tedy jedné devítině."

- Nejsilnější featura je pH, nejslabší organický uhlík, a poměr mezi nimi je jen 1,9. U datasetu se skutečným signálem bývá tenhle poměr v řádu desítek.
- Model tedy nestaví na žádné featuře podstatně víc než na ostatních, což je další doklad slabého signálu.
- Známé zkreslení metody: nadhodnocuje featury s mnoha různými hodnotami, protože nabízejí víc kandidátních prahů. Zde jsou všechny featury spojité se srovnatelnou kardinalitou, takže se zkreslení projeví rovnoměrně a srovnání zůstává férové.

**Když se zeptá na nezkreslenou alternativu:** permutační důležitost, kdy se hodnoty jedné featury náhodně přeházejí a měří se, o kolik klesne skóre na validačních datech.

---

## 5. Závěr

### Buňka 20: kontrola hygienických limitů

> „Poslední buňka porovnává vzorky označené jako pitné s limity, které uvádí popis samotného datasetu. Výsledek je, že je hromadně porušují."

- Z 1278 vzorků označených jako pitné jich 1277 překračuje limit rozpuštěných látek a 1242 limit chloraminů. U pH je mimo povolený rozsah asi polovina naměřených hodnot.
- Prakticky každý vzorek označený jako pitný tedy porušuje limit, podle kterého by pitný být neměl.
- Závěr: označení pitnosti z těchto devíti veličin nevzniklo. Žádný model v datech nenajde závislost, která v nich není.

### Jak uzavřít celou práci

> „Nejlepším modelem je vyladěný náhodný les s F1 0,517 a accuracy 0,642, což je zhruba tři procentní body nad podlahou. Logistická regrese se od podlahy neodliší vůbec, takže mezi třídami neexistuje lineární hranice. Nelineární model nějakou strukturu najde, ale slabou. Příčina je v datech, ne v modelu, a je doložená třemi nezávislými způsoby."

Tři důkazy, které je nutné umět vyjmenovat:

| Důkaz | Co ukazuje |
|---|---|
| korelace všech featur s cílem pod 0,04 | mezi featurami a labelem není lineární vztah |
| informační zisk nejlepšího dělení 0,0068 | ani nejsilnější jediné pravidlo v datech skoro nic nepřinese |
| 1277 z 1278 pitných vzorků porušuje limit TDS | label z těchto veličin nevznikl |

- Odborný název pro tuhle situaci je **vysoká Bayesova chyba**, tedy teoretická dolní mez chybovosti daná tím, jak moc se rozdělení tříd v prostoru featur překrývají. Zde se překrývají téměř úplně.
- Z rozkladu chyby na zkreslení, rozptyl a neredukovatelný šum je tady dominantní třetí člen. Žádnou volbou modelu se nesníží.
- V roli předběžného filtru před laboratorním testem, kterou popisuje zadání, je model nepoužitelný. Ze 400 nepitných vzorků jich 105 označí za pitné. Filtr, který propustí čtvrtinu závadných vzorků, nemá proti plošnému testování co nabídnout.
- Dataset zůstal záměrně. Práce je hodnocena za metodiku, bohatá struktura chybějících hodnot dává čištění dat reálný obsah, a zjištění, že label neodpovídá featurám, je samo o sobě výsledek.

**Když se zeptá, jestli by pomohl jiný model:** mimo notebook bylo změřeno devět variant včetně gradient boostingu, extra trees a k-nejbližších sousedů. Sedm rodin modelů se sbíhá k F1 mezi 0,58 a 0,60 při optimálním prahu. Strop tedy neurčuje volba modelu. Zajímavý detail: logistická regrese s polynomiálními featurami druhého stupně dosáhne skoro na úroveň lesa, což znamená, že rozdíl mezi baseline a lesem způsobuje nelinearita, ne rodina modelu.

---

## Osm vzorců na jednom místě

Rychlé opakování před vstupem. Podrobnosti a nácvik jsou v [08-vzorce-minimum.md](08-vzorce-minimum.md).

| # | Vzorec | Jedna věta k němu |
|---|---|---|
| 1 | $\sigma(z) = \dfrac{1}{1+e^{-z}}$ | převede skóre na pravděpodobnost, nulu zobrazí na 0,5 |
| 2 | $J = -\dfrac{1}{n}\sum_i [y_i\ln\hat p_i + (1-y_i)\ln(1-\hat p_i)]$ | ztráta logistické regrese, trestá sebejisté omyly |
| 3 | $I_H(m) = -\sum_i p_i\log_2 p_i$ | entropie uzlu v bitech, maximum při rovnoměrném zastoupení. $p_i$ je podíl třídy $i$ v uzlu $m$ |
| 4 | $I_G(m) = 1 - \sum_i p_i^2$ | Gini, pravděpodobnost chybného zařazení při losování podle rozdělení v uzlu |
| 5 | $IG = I(D_p) - \frac{\#D_L}{\#D_p}I(D_L) - \frac{\#D_R}{\#D_p}I(D_R)$ | o kolik dělení sníží nečistotu, váženo počty prvků |
| 6 | $TPR=\frac{TP}{TP+FN}$, $PPV=\frac{TP}{TP+FP}$, $ACC=\frac{TP+TN}{P+N}$ | recall má ve jmenovateli skutečnost, precision predikce |
| 7 | $F_1 = 2\cdot\frac{PPV\cdot TPR}{PPV+TPR} = \frac{2TP}{2TP+FP+FN}$ | harmonický průměr, s nulovou složkou je nulový |
| 8 | $z_i = \dfrac{x_i-\mu_i}{\sigma_i}$ | standardizace, parametry jen z trénovací sady |

Nejčastější chyby: chybějící minus u log-lossu, chybějící dvojka v čitateli F1, chybějící vážení v informačním zisku.

---

## Pět vět, kterými se dá práce obhájit

Pokud by zbyla jediná minuta, stačí tohle.

1. **Úloha.** Binární klasifikace pitnosti vody z devíti fyzikálně-chemických měření, 3276 vzorků, poměr tříd 61 ku 39.
2. **Metodika.** Split jako první krok, veškeré předzpracování v pipeline fitované jen na tréninku, porovnání pětinásobnou stratifikovanou cross-validací, tuning náhodným prohledáváním, testovací sada použitá jednou na konci.
3. **Metrika.** Hlavní je F1, protože při nepoměru tříd by accuracy odměnila i model, který menšinovou třídu úplně ignoruje. Přesně to se stalo logistické regresi.
4. **Výsledek.** Vyladěný náhodný les má F1 0,517 a accuracy 0,642 proti podlaze 0,610. Logistická regrese od podlahy nerozlišitelná.
5. **Interpretace.** Slabý výsledek je vlastnost dat, ne chyba postupu, a je doložený třemi nezávislými způsoby. To je legitimní zjištění a je uvedené v závěru práce.

---

## Poznámka k obrázkům

Obrázky v tomto souboru jsou v `priprava/img/` a generuje je skript `priprava/img/generate_images.py`. Čísla v nich pocházejí ze stejného kódu jako notebook, takže sedí s výstupy. Po případné změně notebooku stačí skript spustit znovu:

```
./.venv/Scripts/python.exe priprava/img/generate_images.py
```

Ani obrázky, ani tento soubor nejsou součástí odevzdání.
