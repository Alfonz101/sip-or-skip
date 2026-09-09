# 02 Postup a rozhodnutí

Úroveň 1. Co bylo uděláno, v jakém pořadí a proč. U každého rozhodnutí je zamítnutá alternativa a číslo, které rozhodnutí podpírá. Stále bez vzorců.

---

## Postup v pěti krocích

```
1. Prozkoumat data      ->  co s chybějícími hodnotami, jaké škálování, které featury
2. Rozdělit data        ->  80 % trénink, 20 % test, se stratifikací
3. Postavit pipeline    ->  imputace mediánem -> standardizace -> model
4. Porovnat modely      ->  cross-validace na trénovací sadě, tuning náhodného lesa
5. Vyhodnotit na testu  ->  jednou, na konci, na sadě, která se dosud nepoužila
```

**Pořadí kroků 1 a 2 je klíčové a musí sedět u zkoušky.** Prozkoumání dat (grafy, korelace, popisná statistika) proběhne na celém datasetu, protože jde jen o pohled. Ale jakmile se z dat něco **počítá pro model** (medián pro imputaci, průměr a odchylka pro škálování), musí být data už rozdělená a počítá se pouze z trénovací části. Jinak vzniká data leakage.

---

## Rozhodnutí u dat

### Chybějící hodnoty se doplňují, řádky se nezahazují

| Přístup | Výsledek | Verdikt |
|---|---|---|
| `dropna()` | 2011 řádků | ztráta 38,61 % dat, zamítnuto |
| odstranit řádky se dvěma a více NaN | −160 řádků (4,88 %) | hranice 2 je arbitrární a nelze ji podložit, zamítnuto |
| doplnit vše | 3276 řádků | **zvoleno** |

### Doplňuje se mediánem

Medián je odolný vůči extrémním hodnotám, průměr ne. Zde jsou rozdělení skoro symetrická (rozdíl průměru a mediánu do 5,19 %), takže obě volby dají skoro totéž, ale medián je bezpečnější.

Zamítnuté alternativy: `KNNImputer` (doplní podle nejpodobnějších vzorků) a `IterativeImputer` (predikuje hodnotu regresí z ostatních featur). Obojí je přesnější, ale pomalejší, a hlavně: featury spolu prakticky nekorelují (max. 0,17), takže chybějící hodnotu není z čeho odhadnout. Změřeno mimo notebook, ani jedna varianta nepomohla.

### Doplnění je přípustné, protože chybění nesouvisí s třídou

Ověřeno porovnáním míry chybění u pitných a nepitných vzorků. Rozdíl je nejvýše **1,87 procentního bodu**.

Proč na tom záleží: kdyby hodnoty chyběly převážně u jedné třídy, doplněné mediány by tuto třídu systematicky posouvaly ke středu a zkreslily by výsledek v její neprospěch. Odborně jde o test proti mechanismu MNAR ve vztahu k labelu.

### Binární příznaky chybění se nepřidávají

Nabízí se přidat tři sloupce typu „`Sulfate` chyběl". Zamítnuto: rozdíl v míře chybění mezi třídami je do 1,87 p. b., takže samotný fakt chybění o pitnosti nevypovídá. Tři featury navíc by přidaly jen šum.

### Odlehlé hodnoty se neodstraňují

Podle pravidla 1,5 násobku mezikvartilového rozpětí leží mimo rozsah 366 hodnot, nejvíc u `Hardness` (83, tedy 2,53 % naměřených hodnot sloupce). Alespoň jednu takovou hodnotu má 325 řádků, tedy 9,92 % datasetu.

Důvod ponechání: všechny hodnoty jsou fyzikálně platné. Pravidlo 1,5 · IQR je konvence, ne důkaz o chybě měření. Odstranění by ubralo desetinu už tak slabě signálních dat.

Totéž platí pro 8 extrémních hodnot pH (4 pod 1,0, 4 nad 13,0). Leží v platném rozsahu 0 až 14.

### Žádná redukce featur

Nejvyšší korelace mezi dvojicí featur je 0,17 (`Solids` a `Sulfate`), ostatní pod 0,11. Multikolinearita neexistuje, žádná featura není redundantní.

PCA by nemělo co spojovat a komponenty by ztratily fyzikální význam, takže by se znemožnila interpretace důležitosti featur v analýze chyb.

---

## Rozhodnutí u přípravy dat

### Split 80 : 20 se stratifikací

Trénovací sada 2620 vzorků, testovací 656, z toho 256 pitných. Podíl pitných vychází 39,01 % v tréninku a 39,02 % v testu, tedy shodně s celkem.

`stratify=y` zajistí zachování poměru tříd v obou částech. Bez toho by se poměr náhodně rozešel a testovací skóre by kolísalo podle toho, jak split dopadl.

Zamítnuto: 75 : 25 a 70 : 30 by testovací sadu zvětšily na 819, resp. 983 vzorků za cenu menšího tréninku, což je u slabého signálu nevýhodné.

### Škálování StandardScaler

Směrodatná odchylka featur sahá od 0,78 (`Turbidity`) po 8768,6 (`Solids`), tedy rozdíl čtyř řádů. Bez standardizace by logistická regrese přisoudila featurám s velkými čísly nepřiměřenou váhu.

| Přístup | Verdikt |
|---|---|
| `StandardScaler` | **zvoleno**, rozdělení jsou skoro symetrická, absolutní šikmost nejvýše 0,62 |
| `RobustScaler` | centruje mediánem a škáluje IQR, má smysl u šikmých dat s výraznými odlehlými hodnotami, zde jich je pod 2,53 % na sloupec, přínos by byl nulový |
| `MinMaxScaler` | citlivý na jedinou extrémní hodnotu, která stlačí zbytek do úzkého pásma |
| scaler jako hyperparametr | přidá čas a složitost bez očekávaného rozdílu |

### Vše je v jedné Pipeline

```python
def build_pipeline(model):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', model),
    ])
```

Dva důvody:

1. **Proti leakage.** Při cross-validaci se data dělí opakovaně. `Pipeline` se fituje uvnitř každého foldu zvlášť, takže medián i parametry škálování vznikají pokaždé jen z trénovací části daného foldu.
2. **Férové porovnání.** Oba modely dostanou identicky zpracovaná data, takže rozdíl mezi jejich metrikami jde připsat modelu.

Zamítnuto: samostatný objekt `preprocessor` vkládaný do modelových pipeline (vnořená pipeline komplikuje názvy parametrů při tuningu) a pipeline sestavená zvlášť u každého modelu (kód se opakuje, hrozí rozdílné nastavení).

### Škáluje se i pro náhodný les, i když ho nepotřebuje

Strom dělí podle prahu uvnitř jednoho sloupce a standardizace je monotónní transformace, která pořadí hodnot nemění. Prahy dělení jsou tedy před i po standardizaci ekvivalentní a výsledek stromu je stejný.

Jednotná pipeline je jednodušší než dvě větve a zajistí, že rozdíl mezi modely nepochází z odlišné přípravy dat.

---

## Rozhodnutí u modelů

### Dva modely plus podlaha

| Model | Role |
|---|---|
| `DummyClassifier(strategy='most_frequent')` | referenční podlaha, není to model k porovnání |
| `LogisticRegression` | baseline, lineární přístup |
| `RandomForestClassifier` | vylepšený model, nelineární přístup |

Dvojice lineární a nelineární model je zvolená tak, aby rozdíl mezi nimi měl vysvětlitelnou příčinu, ne jen jiné číslo. Kdyby oba dopadly stejně, znamenalo by to, že v datech nejsou využitelné nelineární vztahy.

### Logistická regrese se neladí

Zůstává na výchozím nastavení, zvýšen je jen `max_iter` na 1000 kvůli konvergenci solveru.

Důvod: vyladěná baseline by zakryla to, co má ukázat, tedy že lineární model na těchto datech selhává. Váhy tříd se testují jako hyperparametr u náhodného lesa, kde je jejich vliv vidět.

Poznámka k obhajobě: mimo notebook bylo změřeno, že logistická regrese s `class_weight='balanced'` dosáhne F1 0,416 místo nuly. Nulové F1 tedy nezpůsobil model, ale výchozí nastavení bez vah.

### Hlavní metrikou je F1

Accuracy je při poměru 61 : 39 zavádějící. Klasifikátor predikující vždy třídu 0 dosáhne 60,99 % accuracy, aniž by rozpoznal jediný pitný vzorek.

Vedle F1 se reportují accuracy, precision, recall, ROC-AUC a matice záměn, aby bylo vidět, z čeho F1 vzniklo.

### Tuning přes RandomizedSearchCV

Šest hyperparametrů, 30 losovaných kombinací, pětinásobná stratifikovaná cross-validace, `scoring='f1'`. Celkem 150 fitů, zhruba půl minuty.

Úplná mřížka by měla 4 · 5 · 4 · 4 · 3 · 2 = 1920 kombinací, tedy 9600 fitů a při 1,4 s na fit zhruba 3,7 hodiny.

### Do porovnání patří i les s výchozím nastavením

Bez řádku před tuningem není vidět, co tuning přinesl. Rozdíl činí 0,106 v F1 (z 0,453 na 0,559).

Na testovací sadě se pak hodnotí jen tři modely: podlaha, baseline a vyladěný les. Les s výchozím nastavením sloužil jen k doložení přínosu tuningu, kandidátem na finální model nebyl.

### Rozhodovací práh zůstává na 0,5

Změřeno: práh 0,44 by zvedl testovací F1 z 0,517 na 0,537, ale accuracy by klesla z 0,642 na 0,553, tedy **pod referenční podlahu 0,610**, a precision z 0,545 na 0,451. Model by hlásil pitnou vodu u dvou třetin vzorků. Zisk 0,02 F1 za ztrátu 0,09 accuracy nedává smysl.

---

## Co obsahuje analýza chyb a proč

| Nástroj | Co ukazuje |
|---|---|
| matice záměn | jaké typy chyb model dělá a v jakém poměru |
| histogram predikovaných pravděpodobností | jak jistý si model je a kde přesně chybuje |
| graf důležitosti featur | o co se model opírá |

Zamítnuto: ROC křivka (ROC-AUC je v tabulce jako číslo) a graf závislosti F1 na prahu (posun prahu je téma, které práce jinde neřeší).

---

## Kontrolní otázky k tomuto souboru

1. Proč musí split předcházet imputaci a škálování?
2. Jaké tři alternativy nakládání s chybějícími hodnotami byly zvažovány a proč zvítězila imputace?
3. Jak bylo ověřeno, že je imputace přípustná?
4. Proč `StandardScaler` a ne `RobustScaler`?
5. Proč se škáluje i pro náhodný les?
6. Proč se neladila logistická regrese?
7. Proč práh zůstal na 0,5, když by nižší zvedl F1?

Pokračování: [03-metody-koncept.md](03-metody-koncept.md)
