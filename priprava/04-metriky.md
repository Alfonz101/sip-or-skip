# 04 Metriky

Úroveň 2. První soubor se vzorci. Všechny jsou v **notaci učitele podle sheetu 2**, protože přesně tyhle bude chtít vidět.

## Co si z celého souboru odnést

Metrika je jedno číslo, které říká, jak dobrý model je. Žádná jediná metrika nestačí, protože každou se dá oklamat. Proto se sleduje víc metrik naráz a jako hlavní se bere **F1**.

Zpaměti (soubor 08):

- šest metrik z matice záměn: TPR, TNR, FPR, ACC, PPV, Prevalence
- F1 ve dvou tvarech

Vysvětlit slovy: proč harmonický průměr, co je AUC, jak prevalence ovlivní precision.

Klíčové číslo práce: vyladěný náhodný les má F1 = 0,517 a accuracy 0,642 proti referenční podlaze 0,610.

## Značení

$P$ je celkový počet pozitivních (třída 1, pitná), $N$ celkový počet negativních (třída 0, nepitná).

| Symbol | Význam |
|---|---|
| $TP$ | true positive: pitná, model řekl pitná |
| $TN$ | true negative: nepitná, model řekl nepitná |
| $FP$ | false positive: nepitná, model řekl pitná. **Falešný poplach.** |
| $FN$ | false negative: pitná, model řekl nepitná. **Přehlédnutí.** |
| $P$ | počet skutečně pozitivních, $P = TP + FN$ |
| $N$ | počet skutečně negativních, $N = TN + FP$ |
| $\hat p(x)$ | pravděpodobnost pitnosti, kterou model vzorku přiřadí |

---

## 1. Matice záměn

Tabulka čtyř čísel: kolikrát model trefil a kolikrát se spletl kterým směrem.

**Pozor na orientaci.** Materiály kurzu ji kreslí takto (řádky = klasifikátor, sloupce = realita):

| Klasifikátor \ Realita | Pozitivní (1) | Negativní (0) |
|---|---|---|
| **Pozitivní (1)** | TP | FP |
| **Negativní (0)** | FN | TN |

`sklearn` a notebook ji vrací **otočenou** (řádky = realita, sloupce = predikce), takže na pozici $[0,0]$ je TN a na $[1,1]$ je TP:

| Realita \ Predikce | Nepitná (0) | Pitná (1) |
|---|---|---|
| **Nepitná (0)** | TN = 295 | FP = 105 |
| **Pitná (1)** | FN = 130 | TP = 126 |

Obě tabulky nesou stejnou informaci. Čísla jsou z vyladěného náhodného lesa na testovací sadě (656 vzorků). Pokud u tabule padne dotaz na matici záměn, nakreslit ji v orientaci učitele a poznamenat, že knihovna vrací transponovanou.

Kontrola součtů: $P = 126 + 130 = 256$ pitných, $N = 295 + 105 = 400$ nepitných, celkem 656.

---

## 2. Šest metrik z matice záměn

**[ZPAMĚTI]** (soubor 08 vzorec A6). Všech šest je přímo v materiálech a je to nejpravděpodobnější dotaz vůbec.

Každá metrika je zlomek: v čitateli počet nějakých případů, ve jmenovateli to, k čemu se vztahují.

**Senzitivita** (true positive rate, recall). Kolik ze skutečně pitných model našel.

$$TPR = \frac{TP}{P} = \frac{TP}{TP+FN}$$

**Specificita** (true negative rate). Kolik ze skutečně nepitných model správně označil.

$$TNR = \frac{TN}{N} = \frac{TN}{TN+FP}$$

**False positive rate.** Jaká část nepitných je označena jako pitná. Doplněk specificity.

$$FPR = \frac{FP}{N} = 1 - TNR$$

**Přesnost** (accuracy). Celkový podíl správných rozhodnutí.

$$ACC = \frac{TP+TN}{P+N}$$

**Prediktivní hodnota pozitivního testu** (precision, positive predictive value). Jaká část z pozitivně označených je skutečně pozitivní.

$$PPV = \frac{TP}{TP+FP}$$

**Prevalence.** Podíl pozitivních v populaci.

$$Prevalence = \frac{P}{P+N}$$

**Rozdíl precision a recall, na který se ptají:** precision má ve jmenovateli **predikce** modelu ($TP+FP$, co model označil za pitné), recall má ve jmenovateli **skutečnost** ($TP+FN$, co je opravdu pitné).

### Dosazení na číslech z práce

Náhodný les po tuningu, testovací sada: TP = 126, TN = 295, FP = 105, FN = 130.

$$TPR = \frac{126}{126+130} = \frac{126}{256} = 0{,}492$$

$$TNR = \frac{295}{295+105} = \frac{295}{400} = 0{,}738 \qquad FPR = \frac{105}{400} = 0{,}263$$

$$ACC = \frac{126+295}{656} = \frac{421}{656} = 0{,}642$$

$$PPV = \frac{126}{126+105} = \frac{126}{231} = 0{,}545$$

$$Prevalence = \frac{256}{656} = 0{,}390$$

**Slovní čtení výsledku:** z vody, kterou model prohlásí za pitnou, je pitná zhruba polovina (55 %). Ze skutečně pitné vody model najde zhruba polovinu (49 %).

---

## 3. Proč nestačí jedna metrika

Každou z dvojice precision a recall lze triviálně vyhnat na jedničku:

- Označit **všechno** za pitné: pak není žádné FN, takže $TPR = 1$. Ale precision spadne na prevalenci, tedy 0,39.
- Označit za pitný **jediný nejjistější** vzorek: pak bývá $PPV = 1$, ale recall je téměř nulový.

Materiály to ukazují na testu infekce: test, který označí všechny za nemocné, má senzitivitu 100 % a specificitu 0 %. Test, který označí všechny za zdravé, má senzitivitu 0 % a specificitu 100 %.

Accuracy má vlastní slepou skvrnu: při nepoměru tříd ji lze zvednout tím, že model menšinovou třídu úplně ignoruje. Klasifikátor predikující vždy „nepitná" má zde accuracy 0,610 a nenajde jediný pitný vzorek.

Proto se sleduje víc metrik současně a jako hlavní se bere F1.

---

## 4. F1 skóre

F1 spojuje precision a recall do jednoho čísla tak, aby stačilo jednu z nich pokazit a F1 spadne.

**[ZPAMĚTI]** (soubor 08 vzorec A7)

$$F_1 = 2\cdot\frac{PPV \cdot TPR}{PPV + TPR} = \frac{2\,TP}{2\,TP + FP + FN}$$

**Pozor:** F1 v materiálech definované není, objevuje se jen ve výstupu `classification_report`. U zkoušky je proto nutné umět ho odvodit z metrik, které v materiálech jsou. Nejčastější chyba: zapomenutá dvojka v čitateli.

Dosazení dvěma způsoby jako kontrola:

$$F_1 = \frac{2\cdot 126}{2\cdot 126 + 105 + 130} = \frac{252}{487} = 0{,}517$$

$$F_1 = 2\cdot\frac{0{,}545\cdot 0{,}492}{0{,}545 + 0{,}492} = \frac{0{,}536}{1{,}037} = 0{,}517$$

### Proč harmonický průměr a ne obyčejný

F1 je **harmonický průměr** precision a recall. Pro kladná čísla platí, že harmonický průměr je menší nebo roven geometrickému a ten aritmetickému, s rovností jen když se hodnoty shodují.

Klíčová vlastnost: **harmonický průměr je tažen dolů tou menší z hodnot, a pokud je jedna nulová, je nulový celý.**

Ukázka na baseline z této práce: logistická regrese má precision i recall nulové, takže F1 = 0. Kdyby model měl precision 1,0 a recall 0,0, aritmetický průměr by dal 0,5 a metrika by ho pochválila, harmonický dá 0 a odhalí ho.

Přesně proto je F1 hlavní metrikou této práce: odhalí modely, které menšinovou třídu ignorují, což accuracy neudělá.

> **[JEN KDYŽ SE PTAJÍ] Zobecnění $F_\beta$**
>
> $$F_\beta = (1+\beta^2)\cdot\frac{PPV\cdot TPR}{\beta^2\, PPV + TPR}$$
>
> Pro $\beta > 1$ váží víc recall, pro $\beta < 1$ víc precision. Pro filtr před laboratorním testem, kde je přehlédnutý závadný vzorek dražší než zbytečný test, by dávalo smysl $F_2$. V práci zůstává $\beta = 1$, protože zadání nedává podklad k asymetrickému ocenění chyb.

---

## 5. Vliv prevalence na precision

**[POCHOPIT]**

Precision **není vlastnost jen modelu**. Závisí i na tom, jak častá je pozitivní třída v datech.

Z Bayesovy věty plyne:

$$PPV = \frac{TPR \cdot \pi}{TPR\cdot\pi + FPR\cdot(1-\pi)}, \qquad \pi = Prevalence$$

Kontrola na našich číslech ($\pi = 0{,}390$, $TPR = 0{,}492$, $FPR = 0{,}263$):

$$PPV = \frac{0{,}492\cdot 0{,}390}{0{,}492\cdot 0{,}390 + 0{,}263\cdot 0{,}610} = \frac{0{,}192}{0{,}192+0{,}160} = 0{,}545$$

Sedí s hodnotou spočítanou přímo z matice záměn.

**Co z toho plyne:** kdyby byl tentýž model nasazen tam, kde je pitná jen desetina vzorků, jeho precision by spadla na 0,17, aniž by se model jakkoli změnil. TPR a FPR se přitom nezmění vůbec. Tohle je klasická past u lékařských testů: velmi dobrý test na vzácnou nemoc má většinu pozitivních výsledků falešných.

---

## 6. ROC křivka a AUC

Model dává pravděpodobnost, ne rovnou třídu. Práh, od kterého se řekne „pitná", se dá posouvat. ROC křivka ukazuje, co se přitom děje s poměrem zásahů a falešných poplachů.

**Konstrukce.** Pro každý možný práh se spočítá dvojice ($FPR$, $TPR$) a body se vynesou do grafu. Křivka jde z bodu (0,0), což je práh 1 a nic není označeno pozitivně, do bodu (1,1), což je práh 0 a všechno je pozitivní. Diagonála odpovídá náhodnému hádání.

**AUC** je plocha pod touto křivkou.

**[ZPAMĚTI, ale slovně, ne integrálem]** (soubor 08 vzorec B6) AUC se rovná pravděpodobnosti, že náhodně vybraný **pozitivní** vzorek dostane od modelu vyšší predikovanou pravděpodobnost než náhodně vybraný **negativní**.

$$AUC = P\big(\hat p(x^{+}) > \hat p(x^{-})\big)$$

Vlastnosti:

- Nezávisí na zvoleném prahu. Měří jen kvalitu **seřazení** vzorků.
- Nezávisí na prevalenci, protože stojí na TPR a FPR, které se s prevalencí nemění.
- 0,5 je náhoda, 1,0 dokonalé seřazení.
- **Hodnota pod 0,5 znamená obrácené seřazení**, tedy že by prohození predikce dalo lepší model.

**Naměřeno:** les 0,660 na testu, logistická regrese 0,548 na testu a 0,477 v cross-validaci.

> **[JEN KDYŽ SE PTAJÍ] Tři záludnosti**
>
> **Proč má logistická regrese AUC 0,548, ale F1 nula?** AUC hodnotí pořadí, které slabou informaci nese. F1 hodnotí tvrdé rozhodnutí při prahu 0,5, který žádná predikce nepřekročí (nejvyšší je 0,4797). Neodporuje si to, měří to dvě různé věci.
>
> **Proč měla v cross-validaci AUC 0,477, tedy pod náhodou?** Při korelacích featur s cílem pod 0,03 model nemá co zachytit a naučí se šum trénovacích dat, který se na validačních foldech obrátí. Kolísání kolem 0,5 oběma směry je přesně to, co se u modelu bez signálu čeká.
>
> **Kdy použít PR křivku místo ROC.** Při silné nevyváženosti dává ROC opticky přívětivý obrázek, protože FPR má velký jmenovatel. Precision-recall křivka je pak informativnější. Zde je poměr 61 : 39, tedy mírný, a ROC-AUC je adekvátní.

---

## 7. Přehled naměřených metrik

Testovací sada, 656 vzorků:

| Model | F1 | ACC | PPV | TPR | ROC-AUC |
|---|---|---|---|---|---|
| Většinová třída | 0,000 | 0,610 | 0,000 | 0,000 | 0,500 |
| Logistická regrese | 0,000 | 0,610 | 0,000 | 0,000 | 0,548 |
| Náhodný les po tuningu | 0,517 | 0,642 | 0,545 | 0,492 | 0,660 |

**Jak to přečíst nahlas:** logistická regrese se od podlahy neodliší vůbec, takže lineární hranice mezi třídami neexistuje. Náhodný les je o 3,2 procentního bodu accuracy nad podlahou a jeho F1 je 0,517 proti nule, takže nějakou strukturu našel, ale slabou.

---

## Kontrolní otázky k tomuto souboru

1. Nakreslete matici záměn v orientaci z materiálů a doplňte čísla z práce.
2. Napište TPR, TNR, FPR, ACC, PPV a dosaďte.
3. Napište F1 v obou tvarech a vysvětlete, proč harmonický průměr.
4. Proč není accuracy vhodná hlavní metrika pro tato data?
5. Co je AUC a co znamená hodnota pod 0,5?
6. Jak závisí precision na prevalenci a proč to u ROC-AUC neplatí?

Pokračování: [05-matematika-logisticka-regrese.md](05-matematika-logisticka-regrese.md)
