# 01 Problém

Úroveň 1. Co se řeší, na jakých datech a proč je to těžké. Žádné vzorce.

---

## Co je za úlohu

**Binární klasifikace s učitelem.** Ze změřených fyzikálně-chemických parametrů vzorku vody se má rozhodnout, zda je voda pitná.

- Vstup: 9 čísel, jeden vzorek vody.
- Výstup: 0 (nepitná) nebo 1 (pitná).
- Učení s učitelem znamená, že trénovací data obsahují správnou odpověď a model se učí ji napodobit.

**Motivace ze zadání:** model by mohl sloužit jako rychlý předběžný filtr před nákladným laboratorním testem. Vzorky označené modelem jako podezřelé by šly do laboratoře, zbytek ne.

**Proč je to klasifikace a ne regrese:** výstup je kategorie, ne spojité číslo. Kdyby se predikovala třeba koncentrace síranů, byla by to regrese.

---

## Jaká jsou data

`data/water_potability.csv` z Kaggle, 3276 vzorků.

| Sloupec | Význam | Jednotka |
|---|---|---|
| `ph` | kyselost nebo zásaditost vody | bezrozměrné, 0 až 14 |
| `Hardness` | tvrdost, obsah vápenatých a hořečnatých solí | mg/l |
| `Solids` | celkové rozpuštěné látky (TDS) | ppm |
| `Chloramines` | chloraminy, dezinfekční prostředek | ppm |
| `Sulfate` | sírany | mg/l |
| `Conductivity` | elektrická vodivost, roste s koncentrací iontů | µS/cm |
| `Organic_carbon` | celkový organický uhlík (TOC) | ppm |
| `Trihalomethanes` | trihalomethany, vedlejší produkt chlorace | µg/l |
| `Turbidity` | zákal, množství nerozpuštěných částic | NTU |
| `Potability` | **cílová proměnná**, 0 nebo 1 | |

Všech devět featur je numerických (`float64`), takže není potřeba žádné kódování kategorických hodnot.

---

## Tři vlastnosti dat, které určily celý postup

### 1. Chybějící hodnoty

Chybí 1434 hodnot ve třech sloupcích: `Sulfate` 781, `ph` 491, `Trihalomethanes` 162.

Alespoň jedna hodnota chybí u **1265 řádků, tedy 38,61 % datasetu**. Zahodit tyto řádky by znamenalo zmenšit dataset z 3276 na 2011.

Důsledek pro práci: hodnoty se doplňují (imputují), nikoli zahazují.

### 2. Nevyvážené třídy

1998 nepitných a 1278 pitných, tedy poměr **60,99 % ku 39,01 %**.

Nevyváženost je mírná, ne extrémní (za problematické se považuje spíš 90 : 10). Přesto stačí k tomu, aby accuracy přestala být použitelná jako hlavní metrika: klasifikátor, který bez učení predikuje pořád jen nepitnou vodu, dosáhne accuracy 60,99 %.

Důsledek pro práci: hlavní metrikou je F1 a do porovnání patří referenční podlaha.

### 3. Slabý signál

Tohle je nejdůležitější vlastnost dat a je nutné ji umět doložit.

**Důkaz A, korelace.** Korelace každé z devíti featur s cílovou proměnnou je pod 0,04. Nejvyšší má `Solids` s hodnotou 0,034. Mezi featurami a labelem tedy neexistuje lineární vztah.

**Důkaz B, nejlepší možné pravidlo.** Nejsilnější jediné dělící pravidlo, jaké v datech existuje, je `Sulfate <= 258,97`. Sníží nečistotu z 0,4758 o pouhých 0,0068 a odděluje kapsu 70 vzorků z 2620. Nejlepší jedno pravidlo v datech je tedy prakticky bezcenné.

**Důkaz C, rozpor s popisem datasetu.** Popis datasetu uvádí pro pitnou vodu limity: TDS do 1000 mg/l, chloraminy do 4 ppm, pH v rozsahu 6,5 až 8,5. Vzorky označené jako pitné tyto limity hromadně porušují:

| Limit | Porušuje | Z naměřených |
|---|---|---|
| TDS do 1000 mg/l | 1277 | 1278 |
| chloraminy do 4 ppm | 1242 | 1278 |
| pH 6,5 až 8,5 | 518 | 1101 |

Prakticky každý vzorek označený jako pitný porušuje limit rozpuštěných látek. Label tedy z těchto devíti veličin nevznikl.

---

## Co z toho plyne pro očekávaný výsledek

Realistický strop je zhruba **0,65 až 0,70 accuracy**. Žádný model nenajde v datech závislost, která v nich není.

Odborný název pro tuto situaci: **vysoká Bayesova chyba**. Bayesova chyba je teoretická dolní mez chybovosti daná tím, jak moc se rozdělení tříd v příznakovém prostoru překrývají. Zde se překrývají téměř úplně. Není to slabina modelu ani chyba v postupu.

**Formulace pro zkoušku:** výsledek kolem 0,64 accuracy je vlastnost dat, ne modelu, a je doložený třemi nezávislými způsoby. To je legitimní zjištění a je uvedené v závěru práce.

---

## Proč dataset zůstal

Zvažovaná alternativa byla vyměnit ho za dataset se silnějším signálem, kde by tuning měl viditelný efekt.

Argumenty pro ponechání:

- Práce je hodnocena za metodiku, ne za výši skóre.
- Bohatá struktura chybějících hodnot (38,61 % řádků) dává čištění dat reálný obsah, ne jen formální krok.
- Zjištění, že label neodpovídá featurám, je samo o sobě výsledek a je v práci doložené.

---

## Kontrolní otázky k tomuto souboru

1. Jaký je typ úlohy a proč to není regrese?
2. Kolik je vzorků, featur a jaký je poměr tříd?
3. Ve kterých třech sloupcích chybí hodnoty a kolik řádků je tím zasaženo?
4. Doložte slabý signál třemi nezávislými způsoby.
5. Co je Bayesova chyba a proč je zde vysoká?

Pokračování: [02-postup-a-rozhodnuti.md](02-postup-a-rozhodnuti.md)
