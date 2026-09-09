# 03 Metody konceptuálně

Úroveň 2. Jak jednotlivé modely fungují. **Záměrně bez jediného vzorce.** Cílem je umět celý mechanismus popsat slovy. Matematika je až v souborech 05 a 06.

---

## Společný rámec

Oba použité modely nepredikují rovnou třídu. Predikují **pravděpodobnost**, že vzorek patří do třídy 1, tedy že je voda pitná. Teprve pak se rozhodne prahováním: pravděpodobnost 0,5 a vyšší znamená pitnou vodu.

Práh 0,5 je volba, ne vlastnost modelu. Dá se posunout a je to samostatná páka na výsledné metriky.

---

## Referenční podlaha (DummyClassifier)

**Není to model.** Je to měřítko.

Nastavení `strategy='most_frequent'` znamená: podívej se, která třída je v trénovacích datech častější, a pak už vždycky předpovídej ji. Žádné učení, žádné featury.

Zde vždy predikuje třídu 0. Jeho accuracy se rovná podílu většinové třídy, tedy 0,610.

**K čemu je:** aby šlo správně přečíst číslo 0,642 u náhodného lesa. Bez podlahy vypadá 64 % jako slušný výsledek. S podlahou je vidět, že přínos modelu je 3,2 procentního bodu.

Jeho F1 pro třídu 1 je nula, protože nikdy žádný pitný vzorek neoznačí.

---

## Logistická regrese

Lineární klasifikátor. Nejjednodušší rozumný model pro binární klasifikaci.

### Jak funguje, čtyři kroky

1. **Vážený součet.** Ke každé featuře přiřadí váhu. Vezme hodnoty featur vzorku, vynásobí je vahami, sečte a přičte posun (bias). Vznikne jedno číslo, které se nazývá skóre nebo logit a může být kdekoli na reálné ose.
2. **Zmáčknutí do pravděpodobnosti.** Skóre projde sigmoidou, což je esovitá funkce, která libovolné reálné číslo převede do intervalu mezi 0 a 1. Velmi záporné skóre dá pravděpodobnost blízkou 0, velmi kladné blízkou 1, nulové skóre dá přesně 0,5.
3. **Učení vah.** Váhy se hledají tak, aby model přiřazoval vysokou pravděpodobnost skutečně pitným vzorkům a nízkou nepitným. Hledání probíhá iterativně, optimalizačním algoritmem, protože pro váhy neexistuje uzavřený vzorec.
4. **Rozhodnutí.** Pravděpodobnost se prahuje na 0,5. To odpovídá skóre nula.

### Co model geometricky dělá

Rozděluje prostor featur **rovnou nadrovinou**. V devíti rozměrech je to osmirozměrná plocha. Na jedné straně je pitná voda, na druhé nepitná.

Odtud plyne jak síla, tak omezení. Model je jednoduchý, rychlý a interpretovatelný (váha featury přímo říká, jak moc a kterým směrem featura rozhodnutí ovlivňuje). Ale pokud jsou třídy oddělitelné jen zakřivenou hranicí nebo kombinací typu „vysoké pH **při současně** nízké tvrdosti", lineární model to nenajde.

### Co se stalo v této práci

Model se naučil váhy s absolutní hodnotou nejvýše 0,060 a posun −0,448.

Posun sám o sobě odpovídá pravděpodobnosti 0,390, což je přesně podíl pitných vzorků v datech. Jinými slovy: **model se naučil apriorní pravděpodobnost a featury s ní pohnou jen nepatrně.**

Aby predikce překročila práh 0,5, muselo by skóre překonat hodnotu 0,448, zatímco největší váha je 0,060. Nejvyšší pravděpodobnost, které model vůbec dosáhne, je 0,480 na testu a 0,478 na tréninku. Nikdy tedy nepředpoví pitnou vodu.

Důsledek: model se chová identicky jako referenční podlaha, F1 je nula.

---

## Rozhodovací strom

Nelineární model postavený na postupném dělení dat podle jednoduchých pravidel.

### Jak funguje, pět kroků

1. **Start.** V kořeni jsou všechna trénovací data smíchaná, poměr tříd 61 : 39. Množina je maximálně nesourodá.
2. **Hledání dělení.** Algoritmus vyzkouší všechny featury a u každé všechny smysluplné prahy (například `Sulfate <= 258,97`). Pro každé takové dělení spočítá, jak moc by se obě vzniklé skupiny staly sourodějšími než rodičovská množina. Míra nesourodosti se nazývá **impurita** neboli nečistota.
3. **Výběr.** Vybere dělení, které impuritu sníží nejvíc, a data rozdělí na dvě větve.
4. **Rekurze.** Totéž zopakuje uvnitř každé větve, dokud nenarazí na zastavovací podmínku (množina je čistá, dosažena maximální hloubka, v uzlu je příliš málo vzorků).
5. **Predikce.** V každém listu se uloží poměr tříd. Nový vzorek propadne stromem podle podmínek až do listu a poměr tříd toho listu je jeho predikovaná pravděpodobnost.

### Dvě vlastnosti, které je nutné zmínit

**Hladovost.** V každém uzlu se vybírá lokálně nejlepší dělení, bez ohledu na to, co se stane o dvě úrovně níž. Není to zaručeně nejlepší strom. Hledání globálně optimálního stromu je výpočetně neproveditelné, hladový postup je praktický kompromis.

**Vysoký rozptyl.** Strom rostoucí do čistých listů se naučí trénovací data nazpaměť. Malá změna v trénovacích datech může vést ke zcela jinému stromu. To je hlavní slabina a přesně to řeší náhodný les.

### Co umí a neumí

Umí libovolně složitou hranici složenou z řezů rovnoběžných s osami, takže zvládne i interakce mezi featurami. Nepotřebuje škálování, protože porovnává hodnoty uvnitř jednoho sloupce s prahem.

Neumí hladké šikmé hranice, ty musí schodovitě aproximovat. Je citlivý na nevyvážená data.

### Co se stalo v této práci

Nejlepší jediné dělení v celých datech je `Sulfate <= 258,97`. Levá větev obsahuje 70 vzorků, z nichž je 74 % pitných. Pravá větev obsahuje zbylých 2550 vzorků s 38 % pitných, tedy skoro stejný poměr jako v kořeni.

Znamená to, že v datech existuje jen malá kapsa, ne skutečná hranice mezi třídami. Strom o hloubce 1 by dosáhl accuracy 0,623 proti podlaze 0,610.

---

## Náhodný les

Soubor mnoha stromů. Anglicky ensemble, česky seskupení. Základní myšlenka podle materiálů: **více hlav víc ví**.

### Jak funguje, čtyři kroky

1. **Různá data pro každý strom.** Z trénovací sady se losováním **s vracením** vytvoří mnoho vzorků stejné velikosti. Tomu se říká bootstrap. Každý strom tak vidí trochu jinou verzi dat, některé vzorky vícekrát, jiné vůbec.
2. **Různé featury při každém dělení.** Strom se v každém uzlu nedívá na všech devět featur, ale jen na náhodnou podmnožinu (zde tři). To brání tomu, aby všechny stromy začínaly stejným nejsilnějším dělením.
3. **Stromy rostou hluboko.** Jednotlivě přeučují, a to nevadí.
4. **Průměrování.** Predikce všech stromů se zprůměruje. Ve scikit-learn se průměrují predikované pravděpodobnosti.

### Proč to funguje

Jednotlivý hluboký strom má **nízké zkreslení** (dokáže zachytit složitou strukturu) a **vysoký rozptyl** (kolísá podle konkrétních dat).

Průměrování mnoha odhadů rozptyl snižuje. Zkreslení zůstává nízké, protože se průměrují stejně stavěné modely. Výsledkem je model s nízkým zkreslením i rozptylem.

**Zásadní detail:** stromy nejsou nezávislé, protože se učí na překrývajících se datech. Čím jsou si podobnější, tím míň průměrování pomůže. Právě proto les losuje featury: aby stromy byly co nejméně podobné. Bez tohoto kroku by to byl jen obyčejný bagging a zlepšení by bylo menší.

### Bonus zdarma: out-of-bag chyba

Každý strom nevidí zhruba 37 % vzorků, protože se losovalo s vracením. Pro každý vzorek se dá udělat predikce jen z těch stromů, které ho v tréninku neměly, a porovnat se skutečností. Vznikne odhad chyby na neznámých datech, aniž by bylo potřeba oddělovat další validační sadu.

Zde vychází out-of-bag accuracy 0,651 proti testovacím 0,642, což potvrzuje, že model nepřeučuje nad rámec očekávání.

### Co se stalo v této práci

400 stromů, průměrná hloubka 21,3, průměrně 155 listů na strom.

Predikované pravděpodobnosti se drží v pásmu 0,20 až 0,87 a nikdy nedosáhnou krajů. Důvod: průměr 400 čísel, navíc z listů, kde je nejméně 8 vzorků, extrémy vyhladí. Model si tedy není jistý u žádného vzorku.

---

## Poznámka k materiálům

Sheet 5 popisuje bagging tak, že se dataset rozdělí na menší podmnožiny a výsledek vzniká **většinovým hlasováním** klasifikátorů. To je správný popis obecného principu.

Dva upřesňující detaily pro případný dotaz:

1. Standardní bagging losuje s vracením vzorek stejné velikosti jako původní dataset, ne menší disjunktní části. Právě proto zůstává zhruba 37 % vzorků mimo.
2. Scikit-learn v `RandomForestClassifier` neprovádí většinové hlasování, ale **průměruje predikované pravděpodobnosti**. U vyvážených stromů dá obojí podobný výsledek, ale není to totéž.

---

## Bagging proti boostingu

Materiály staví tyto dva přístupy vedle sebe, takže dotaz je pravděpodobný.

| | Bagging (náhodný les) | Boosting |
|---|---|---|
| pořadí stromů | paralelně, nezávisle | sekvenčně, každý opravuje předchozí |
| co snižuje | hlavně rozptyl | hlavně zkreslení |
| typ stromů | hluboké, silné | mělké, slabé |
| výsledek | průměr nebo hlasování | vážený součet podle úspěšnosti |
| riziko přeučení | nižší | vyšší |

V této práci byl boosting změřen mimo notebook a nedopadl lépe, což potvrzuje, že limit je v datech.

---

## Shrnutí do tří vět

- **Logistická regrese** kreslí rovnou hranici. Zde selhala úplně, protože rovná hranice mezi třídami neexistuje.
- **Rozhodovací strom** kreslí schodovitou hranici a zvládá interakce, ale sám o sobě kolísá.
- **Náhodný les** zprůměruje mnoho záměrně odlišných stromů, čímž si nechá jejich schopnosti a zbaví se kolísání.

---

## Kontrolní otázky k tomuto souboru

1. Popište logistickou regresi ve čtyřech krocích, bez vzorce.
2. Proč logistická regrese na těchto datech nikdy nepredikuje pitnou vodu?
3. Co je impurita a jak strom vybírá dělení?
4. Proč je stavba stromu hladová a co to znamená?
5. Jaké dva zdroje náhody obsahuje náhodný les a proč tam jsou?
6. Co je out-of-bag chyba a proč je zdarma?
7. Jaký je rozdíl mezi baggingem a boostingem?

Pokračování: [04-metriky.md](04-metriky.md)
