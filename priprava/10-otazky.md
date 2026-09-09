# 10 Otázky u zkoušky

Tři vrstvy podle hloubky. Vrstva A je o práci, vrstva B o metodách a matematice, vrstva C o nepříjemných místech.

Odpovědi jsou formulované tak, jak je lze vyslovit. Ke každé patří konkrétní číslo.

---

## Vrstva A: práce a rozhodnutí

**Popište úlohu jednou větou.**
Binární klasifikace: z devíti fyzikálně-chemických parametrů vzorku vody predikovat, zda je voda pitná. 3276 vzorků, třídy nevyvážené v poměru 61 ku 39.

**Proč jste nepoužili accuracy jako hlavní metriku?**
Třídy jsou nevyvážené. Klasifikátor predikující vždy nepitnou vodu dosáhne 60,99 % accuracy a nerozpozná jediný pitný vzorek. F1 je harmonický průměr precision a recall, a protože harmonický průměr s nulovou složkou je nula, takový model odhalí.

**Proč jste neodstranili řádky s chybějícími hodnotami?**
Alespoň jedna hodnota chybí u 1265 řádků, tedy 38,61 % datasetu. Odstranění by ho zmenšilo na 2011 řádků. Ztráta více než třetiny vzorků je u datasetu se slabým signálem neúnosná.

**Jak jste ověřili, že je doplnění hodnot přípustné?**
Porovnáním míry chybění mezi třídami. Rozdíl je nejvýše 1,87 procentního bodu, chybění tedy nesouvisí s cílovou proměnnou. Kdyby hodnoty chyběly převážně u jedné třídy, doplněné mediány by ji systematicky posouvaly ke středu a zkreslily by výsledek v její neprospěch.

**Proč medián a ne průměr?**
Medián není ovlivněný extrémními hodnotami. Zde jsou rozdělení skoro symetrická, rozdíl průměru a mediánu je do 5,19 %, takže obě volby dají skoro totéž, ale medián je bezpečnější.

**Co je data leakage a kde konkrétně by ve vaší práci mohl vzniknout?**
Únik informace z testovací sady do trénování. Konkrétně při výpočtu mediánu pro imputaci a při výpočtu průměru a odchylky pro škálování, pokud by se počítaly z celého datasetu před rozdělením. Třetí místo by byl výběr hyperparametrů podle testovací sady. Všem třem brání pořadí kroků a `Pipeline`.

**Proč je preprocessing v pipeline a ne provedený zvlášť?**
Při cross-validaci se data dělí opakovaně. Kdyby byl preprocessing proveden jednou předem, každý validační fold by obsahoval informaci ze zbytku dat. `Pipeline` se fituje uvnitř každého foldu zvlášť, tedy pětkrát z jiných čtyř pětin trénovacích dat.

**Proč `RandomForest` a ne jiný model?**
Zachytí nelineární interakce mezi featurami, které lineární model zachytit nemůže, takže rozdíl proti baseline má vysvětlitelnou příčinu. Zároveň má intuitivní hyperparametry, nevyžaduje škálování a poskytuje důležitost featur pro analýzu chyb.

**Váš model má accuracy jen kolem 0,64. Není to málo?**
Je, a je to vlastnost dat, ne modelu. Doložím to třemi způsoby. Za prvé, korelace všech featur s cílem je pod 0,04. Za druhé, nejlepší jediné dělení stromu sníží Gini z 0,4758 jen o 0,0068. Za třetí, ze vzorků označených jako pitné jich 1277 z 1278 porušuje limit rozpuštěných látek uvedený v popisu datasetu. Label z těchto featur nevznikl.

**Proč `StandardScaler` a ne `RobustScaler` nebo `MinMaxScaler`?**
`RobustScaler` má smysl u šikmých rozdělení s výraznými odlehlými hodnotami. Zde je absolutní šikmost nejvýše 0,62 a odlehlých hodnot pod 2,53 % na sloupec. `MinMaxScaler` je citlivý na jedinou extrémní hodnotu, která stlačí zbytek do úzkého pásma.

**Proč jste neodstranili odlehlé hodnoty?**
Alespoň jednu má 325 řádků, tedy 9,92 % datasetu, a všechny leží ve fyzikálně platném rozsahu. Pravidlo 1,5 · IQR je konvence, ne důkaz o chybě měření.

**Proč jste nepoužili PCA?**
PCA má smysl při redundantních featurách nebo vysoké dimenzi. Zde je 9 featur a nejvyšší vzájemná korelace 0,17, takže není co spojovat. Komponenty by navíc ztratily fyzikální význam a znemožnily interpretaci důležitosti featur.

**Jak jste poznali, že featury nejsou redundantní?**
Z korelační matice. Mimo diagonálu je nejvyšší hodnota 0,17 mezi `Solids` a `Sulfate`, zbytek pod 0,11.

**Ověřili jste, že by doplnění před splitem opravdu uškodilo?**
Rozdíl mezi mediánem z trénovací sady a z celého datasetu je 0,0017 u `ph`, 0,0568 u `Trihalomethanes` a nula u `Sulfate`, takže dopad by byl zanedbatelný. Zjistit se to ale dá až porovnáním s testovacími daty, která model znát nesmí. Metodika se řídí tím, co je známo předem.

**Proč se `StandardScaler` aplikuje i na `RandomForest`, když ho nepotřebuje?**
Standardizace je monotónní transformace a pořadí hodnot ve sloupci nemění, takže prahy dělení jsou ekvivalentní a výsledek stromu je stejný. Jednotná pipeline zajistí, že rozdíl mezi modely pochází z modelu, ne z odlišné přípravy dat.

**Proč má logistická regrese F1 rovné nule?**
Žádná predikovaná pravděpodobnost nepřekročí práh 0,5, nejvyšší je 0,4797. Model označí všechno za nepitné, TP i FP jsou nulové, takže precision i recall vycházejí nula. Příčina je v tom, že bias je −0,4477 a největší koeficient 0,0604, takže featury nedokážou skóre přetlačit přes nulu.

**Proč po tuningu klesla accuracy, když se model zlepšil?**
Optimalizovalo se F1, ne accuracy. Vybraná kombinace obsahuje `class_weight='balanced'`, což posunulo model k častější predikci pitné vody: recall vzrostl z 0,349 na 0,553, precision klesl z 0,648 na 0,566. Přibyly nalezené pitné vzorky i falešné poplachy, takže celkový podíl správných predikcí mírně klesl z 0,672 na 0,661.

**Proč `RandomizedSearchCV` běží nad pipeline a ne nad samotným modelem?**
Aby se imputace i škálování počítaly uvnitř každého foldu zvlášť. Parametry modelu se proto adresují prefixem `model__`.

**Kde model dělá chyby?**
V pásmu predikované pravděpodobnosti 0,4 až 0,6 leží 379 z 656 testovacích vzorků a chybovost v něm je 42,7 %, tedy blízko házení mincí. Mimo pásmo je chybovost 26,4 %. Predikce se navíc pohybují jen mezi 0,20 a 0,87, model si není jistý u žádného vzorku.

**Co říká matice záměn vyladěného lesa?**
Ze 400 nepitných model označí správně 295 a 105 chybně jako pitné. Ze 256 pitných jich 126 najde a 130 přehlédne. Pitnou vodu tedy odhalí zhruba v polovině případů.

**Je model použitelný v praxi, kterou popisujete v úvodu?**
Není a je to v závěru práce napsané. Jako filtr před laboratorním testováním by ze 400 nepitných vzorků propustil 105 jako pitné. Filtr, který propustí čtvrtinu závadných vzorků, nemá proti plošnému testování co nabídnout.

**Zkoušeli jste zlepšit výsledek jinými modely nebo jinou imputací?**
Ano, mimo notebook. Devět variant hodnocených toutéž cross-validací skončilo po vyladění prahu shodně kolem F1 0,59. Strop je tedy v datech, ne ve volbě modelu.

**Co byste udělali jinak, kdybyste měli víc času?**
Porovnal bych `KNNImputer` a `IterativeImputer` proti mediánu jako hyperparametr pipeline. Zkusil bych gradient boosting, který zvládá chybějící hodnoty nativně. A ověřil bych signál na jiném datasetu o kvalitě vody, abych odlišil slabinu modelu od slabiny dat.

**Jak zajistíte, že jsou výsledky reprodukovatelné?**
Konstantou `RANDOM_STATE = 42` předávanou všemu, co pracuje s náhodou: split, bootstrap a výběr featur v lese, míchání foldů, losování kombinací v tuningu.

---

## Vrstva B: metody a matematika

**Jak funguje logistická regrese?**
Spočítá vážený součet featur plus bias, výsledek prožene sigmoidou a získá pravděpodobnost třídy 1. Váhy se hledají maximalizací věrohodnosti, ekvivalentně minimalizací log-lossu. Rozhodnutí vzniká prahováním na 0,5, což odpovídá skóre nula, tedy nadrovině v prostoru featur.

**Napište sigmoidu a její derivaci.**
$\sigma(z) = \frac{1}{1+e^{-z}}$ a $\sigma'(z) = \sigma(z)(1-\sigma(z))$. Derivace je maximální v nule, kde má hodnotu 0,25, a k okrajům jde k nule. Model tedy skoro nereaguje na vzorky, které už klasifikuje jistě.

**Proč se používá právě sigmoida?**
Protože model předpokládá, že logit, tedy logaritmus poměru šancí $\ln\frac{p}{1-p}$, je lineární funkcí featur. Vyjádřením $p$ z této rovnice vznikne přesně sigmoida. Je to inverzní funkce k logitu.

**Napište ztrátovou funkci logistické regrese a vysvětlete její tvar.**
$J = -\frac{1}{n}\sum[y_i\ln\hat p_i + (1-y_i)\ln(1-\hat p_i)]$. Vzniká záporným logaritmem věrohodnosti $\prod \hat p_i^{y_i}(1-\hat p_i)^{1-y_i}$. Pro $y=1$ zbyde $-\ln\hat p$, což jde k nule při jisté správné predikci a k nekonečnu při jisté chybné. Model je tedy tvrdě trestán za sebejisté omyly.

**Jak se ta ztráta minimalizuje?**
Gradientně, protože uzavřené řešení neexistuje. Gradient je $\frac{1}{n}\sum(\hat p_i - y_i)x_{ij}$, tedy vážený průměr featur s chybou predikce jako vahou. Úloha je konvexní, Hesián $\frac{1}{n}X^TSX$ je pozitivně semidefinitní, takže existuje jediné globální minimum. Scikit-learn používá solver lbfgs.

**Proč jste zvýšili `max_iter` na 1000?**
Výchozích 100 iterací lbfgs nestačilo ke splnění tolerance a scikit-learn vypsal varování o konvergenci.

**Co znamená parametr C?**
Převrácenou sílu L2 regularizace. Malé C znamená silnou penalizaci a malé váhy, velké C slabou. Výchozí je 1. Regularizace je citlivá na měřítko featur, což je druhý důvod pro standardizaci.

**Co je entropie?**
Střední množství informace v bitech potřebné k určení třídy náhodně vybraného vzorku z uzlu: $I_H(m) = -\sum_i p(i|m)\log_2 p(i|m)$. Maximální při rovnoměrném zastoupení tříd, pro dvě třídy 1 bit, nulová u stejnorodé množiny. Minus je tam proto, že logaritmus čísla pod jedničkou je záporný. V kořeni našeho stromu vychází 0,9648 bitu, protože poměr 61 : 39 je blízko rovnoměrnému.

**Co je Gini impurita a jak souvisí s entropií?**
$I_G(m) = 1 - \sum_i p(i|m)^2$, což se rovná $\sum_i p(i|m)(1-p(i|m))$. Je to pravděpodobnost chybného zařazení, kdyby se třída losovala podle rozdělení v uzlu. Obě míry jsou konkávní, maximální při rovnoměrném rozdělení a nulové u čistého uzlu, proto vedou k podobným stromům. Gini je Taylorovou aproximací entropie a je výchozí, protože nepočítá logaritmus.

**Proč se nepoužívá impurita založená na chybě klasifikace?**
$I_E(m) = 1 - \max_i p(i|m)$ nemá v maximu derivaci, což může působit problémy při numerické optimalizaci.

**Jak strom vybírá dělení?**
Pro každou featuru a každý kandidátní práh spočítá informační zisk $IG = I(D_p) - \frac{\#D_{p,L}}{\#D_p}I(D_{p,L}) - \frac{\#D_{p,R}}{\#D_p}I(D_{p,R})$ a vybere maximum. Postup je hladový, rozhoduje se lokálně. Vážení podílem vzorků je nutné, jinak by algoritmus preferoval odříznutí jediného čistého vzorku.

**Spočítejte informační zisk na konkrétním dělení z vaší práce.**
Kořen má 2620 vzorků, $p(1|m) = 0{,}3901$, tedy Gini $2\cdot0{,}3901\cdot0{,}6099 = 0{,}4758$. Dělení `Sulfate <= 258,97` dá levou větev se 70 vzorky a Gini 0,3820 a pravou s 2550 vzorky a Gini 0,4714. Zisk je $0{,}4758 - \frac{70}{2620}\cdot0{,}3820 - \frac{2550}{2620}\cdot0{,}4714 = 0{,}0068$.

**Proč mají stromy sklon k přeučení a jak se tomu brání?**
Pokud se hloubka neomezí, listy skončí s jednoprvkovými množinami a strom se chová jako paměť na trénovací data. Brání se buď pre-pruningem, tedy omezením růstu předem, nebo post-pruningem, kdy se hotové větve odstraňují zpětně. V práci je použit pre-pruning přes `min_samples_leaf=8`.

**Co je bagging a proč pomáhá?**
Trénink mnoha modelů na bootstrapových vzorcích a agregace jejich predikcí. Průměrování snižuje rozptyl. Pro nezávislé odhady klesá rozptyl jako $\sigma^2/B$, pro korelované na $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$. Zkreslení zůstává stejné, protože se průměrují stejně stavěné modely.

**Čím se náhodný les liší od obyčejného baggingu stromů?**
Náhodným výběrem featur při každém dělení. Bez něj by všechny stromy začínaly nejsilnějším dělením a byly by silně korelované, takže by člen $\rho\sigma^2$ zůstal vysoký. Podvýběr korelaci sníží za cenu mírně horších jednotlivých stromů.

**Kolik featur les zvažuje při dělení?**
Při `max_features='sqrt'` je to $\lfloor\sqrt{9}\rfloor = 3$, při `'log2'` je to $\lfloor\log_2 9\rfloor = 3$. Pro devět featur jsou obě nastavení totožná, takže tuning mezi nimi rozlišit nemohl.

**Co je out-of-bag chyba?**
Při losování s vracením nevidí každý strom zhruba 36,8 % vzorků, protože $(1-1/n)^n$ jde k $e^{-1}$. Predikce pro vzorek se udělá jen ze stromů, které ho v tréninku neměly. Vzniká odhad zobecňovací chyby bez oddělené validační sady. Zde vychází 0,651 proti testovacím 0,642.

**Jak les počítá pravděpodobnost?**
Scikit-learn průměruje pravděpodobnosti z jednotlivých stromů, kde pravděpodobnost stromu je podíl třídy v listu, do kterého vzorek propadl. Materiály popisují obecný bagging jako většinové hlasování, což je popis principu, ale implementace v `RandomForestClassifier` průměruje pravděpodobnosti.

**Jak se počítá důležitost featur a jakou má slabinu?**
Součet váženého poklesu impurity přes všechny uzly dělící podle dané featury, průměrovaný přes stromy a normovaný na jedničku. Slabina: nadhodnocuje featury s mnoha různými hodnotami, protože nabízejí víc kandidátních prahů. Nezkreslenou alternativou je permutační důležitost.

**Vysvětlete precision a recall.**
Precision je podíl skutečně pitných mezi těmi, které model za pitné označil, tedy kolik z poplachů je pravých. Recall je podíl nalezených mezi všemi skutečně pitnými, tedy kolik jsem jich nepřehlédl. Precision trestá falešně pozitivní, recall falešně negativní.

**Co je ROC křivka a AUC?**
ROC vynáší TPR proti FPR pro všechny možné prahy. AUC je plocha pod ní a rovná se pravděpodobnosti, že náhodný pozitivní vzorek dostane vyšší skóre než náhodný negativní. Nezávisí na prahu ani na poměru tříd, měří jen kvalitu seřazení. 0,5 je náhoda.

**Proč je cross-validace lepší než jeden holdout?**
Každý vzorek je právě jednou ve validační části, takže se využije celý dataset a výsledek nezávisí na tom, které vzorky padly do jediné validační sady. Výsledný průměr z pěti hodnot má nižší rozptyl.

**Co je stratifikovaná cross-validace?**
Dělení do foldů zachovávající poměr tříd. Bez ní by při 39 % pozitivních a 524 vzorcích na fold poměr kolísal a metriky menšinové třídy by kolísaly s ním.

**Co je zkreslení a rozptyl a kde se ve vaší práci projevily?**
Zkreslení je systematická chyba plynoucí z omezení třídy modelů, rozptyl je citlivost na konkrétní trénovací data. Logistická regrese má vysoké zkreslení a nízký rozptyl, hluboký strom naopak. Náhodný les si drží nízké zkreslení stromu a rozptyl srazí průměrováním. Třetí člen rozkladu, neredukovatelný šum, je zde dominantní.

**Co dělá `class_weight='balanced'`?**
Nastaví váhu třídy jako $w_k = \frac{n}{K n_k}$, zde 0,820 a 1,282. Váhy vstupují do ztrátové funkce, u stromu do vážených četností při výpočtu impurity. Efekt je ekvivalentní posunu prahu na $\frac{1}{1+w_1/w_0} = 0{,}390$, tedy na prevalenci pozitivní třídy.

**Jaký je rozdíl mezi parametrem a hyperparametrem?**
Parametry se učí z dat minimalizací ztráty: váhy a bias u logistické regrese, prahy a struktura u stromů. Hyperparametry se volí před učením a řídí jeho průběh: `C`, `n_estimators`, `max_depth`, `class_weight`. Ladí se na validačních datech, nikdy na testovacích.

**Proč `RandomizedSearchCV` a ne `GridSearchCV`?**
Úplná mřížka má 1920 kombinací a 9600 fitů, tedy zhruba 3,7 hodiny. Random search vylosuje 30 kombinací, tedy 150 fitů a půl minuty. Pravděpodobnost trefit se do nejlepších 5 % prostoru je při 30 losováních $1-0{,}95^{30} = 0{,}785$ a nezávisí na počtu dimenzí, zatímco velikost mřížky roste s dimenzí exponenciálně.

---

## Vrstva C: nepříjemné otázky

**Logistická regrese má v cross-validaci ROC-AUC 0,477, tedy pod náhodou. Jak je to možné?**
AUC pod 0,5 znamená obrácené seřazení. Při korelacích pod 0,03 model nemá co zachytit a naučí se šum trénovacích dat, který se na validačních foldech obrátí. Kolísání kolem 0,5 oběma směry je přesně to, co se u modelu bez signálu čeká. Na testu vychází 0,548, tedy nad náhodou, což tuto interpretaci potvrzuje.

**Logistická regrese má na testu AUC 0,548, ale F1 nula. To si neodporuje?**
Neodporuje. AUC hodnotí pořadí vzorků podle skóre, které slabou informaci nese. F1 hodnotí tvrdé rozhodnutí při prahu 0,5, který žádná predikce nepřekročí, protože nejvyšší je 0,4797. Při nižším prahu by F1 nulové nebylo.

**Vybíral jste hyperparametry podle F1 v cross-validaci a pak reportujete F1 na testu. Není to nefér?**
Naopak, je to jediný korektní postup. CV skóre 0,559 je vychýlené optimisticky, protože jde o maximum ze třiceti zašuměných odhadů. Testovací skóre 0,517 je nestranné, protože testovací sada nebyla při výběru použita. Rozdíl 0,042 odpovídá očekávané velikosti tohoto vychýlení.

**Použil jste `random_state=42` všude. Neznamená to, že výsledky platí jen pro tento seed?**
Znamená to, že jsou reprodukovatelné. Míra závislosti na seedu se dá změřit opakováním s jinými hodnotami nebo `RepeatedStratifiedKFold`. Rozdíl mezi modely je 0,5 F1 bodu, zatímco šum mezi foldy je v řádu setin, takže závěr o pořadí modelů je stabilní. Bez pevného seedu by naopak nešlo tvrdit nic.

**Proč jste netuningoval i logistickou regresi? Není porovnání nefér vůči ní?**
Je to vědomé rozhodnutí. Baseline má ukázat výchozí stav, ne nejlepší dosažitelný lineární model. Mimo notebook bylo změřeno, že s `class_weight='balanced'` dosáhne F1 0,416 místo nuly a s `PolynomialFeatures(2)` dokonce 0,540, tedy skoro jako les. To potvrzuje, že rozdíl mezi modely způsobuje nelinearita, ne kvalita tuningu.

**Není `min_samples_leaf=8` s neomezenou hloubkou protimluv?**
Není. Hloubka a velikost listu jsou dvě různá omezení. Neomezená hloubka dovolí stromu jít hluboko tam, kde jsou data hustá, minimální velikost listu zaručí, že žádný list nestojí na jednom nebo dvou vzorcích. Naměřeno: stromy se zastavily samy v průměrné hloubce 21,3 se 155 listy.

**Proč jste nezkusil posunout rozhodovací práh, když by to zvedlo F1?**
Bylo to změřeno. Práh 0,44 zvedne testovací F1 z 0,517 na 0,537, ale accuracy klesne z 0,642 na 0,553, tedy pod referenční podlahu 0,610, a precision z 0,545 na 0,451. Model by hlásil pitnou vodu u dvou třetin vzorků. Zisk 0,02 F1 za ztrátu 0,09 accuracy nedává smysl.

**Imputace mediánem zmenšuje rozptyl sloupce. Nevadí to?**
Vadí a je to přiznaná cena. U `Sulfate` chybí 781 z 3276 hodnot, rozptyl tedy klesne zhruba o čtvrtinu a v histogramu vznikne umělý vrchol na mediánu. Alternativou by bylo zahodit 38,61 % řádků, což je horší. Chytřejší imputace byla změřena a nepomohla, protože korelace mezi featurami nepřesahují 0,17, takže chybějící hodnotu není z čeho odhadnout.

**Není `class_weight='balanced'` při poměru 61 : 39 zbytečné?**
Nevyváženost je mírná, ale efekt je měřitelný: F1 vzrostlo z 0,453 na 0,559. Váhy navíc nebyly nastaveny předem, ale vybrány tuningem jako jeden z hyperparametrů, tedy na základě dat.

**Vaše důležitosti featur jsou skoro rovnoměrné. Neznamená to, že model nic nedělá?**
Znamená to, že se opírá o všechny featury zhruba stejně, což je při korelacích pod 0,04 očekávané. Model něco dělá, jeho F1 je 0,517 proti nule u lineárního modelu, ale opírá se o slabé nelineární kombinace, ne o jednu silnou featuru. Poměr nejsilnější ku nejslabší je 1,9, u datasetu se skutečným signálem bývá v řádu desítek.

**Jak víte, že problém není v tom, že jste model špatně nastavil?**
Devět nezávislých variant včetně gradient boostingu, extra trees, KNN a polynomiálně rozšířené logistické regrese skončilo po optimalizaci prahu shodně mezi F1 0,58 a 0,60. Kdyby šlo o chybu nastavení, jiné rodiny modelů by dopadly jinak.

**Dataset je podle vás vadný. Proč jste na něm tedy stavěl práci?**
Zjištění, že label neodpovídá featurám, je samo o sobě výsledek a je doložené třemi nezávislými způsoby. Práce je hodnocena za metodiku, a ta je na tomto datasetu obhajitelná celá.

**Co by se stalo, kdybyste použil 10 foldů místo 5?**
Model by trénoval na 90 % místo 80 % trénovacích dat, odhad by byl méně pesimisticky vychýlený, ale s vyšším rozptylem a dvojnásobným časem. Tuning by znamenal 300 fitů místo 150. U slabého signálu, kde se skóre kombinací liší v setinách, by to výsledek nezměnilo.

**Co by se změnilo, kdyby byla data vyvážená 50 : 50?**
Referenční podlaha by klesla na 0,5, accuracy by přestala být zavádějící a `class_weight` by ztratil smysl. Precision by se změnila, protože závisí na prevalenci, zatímco TPR, FPR a tedy i ROC-AUC ne.

**Vaše matice záměn je otočená oproti té z přednášky.**
Ano, `sklearn` vrací matici s realitou v řádcích a predikcí ve sloupcích, tedy na pozici nula nula je TN a na jedna jedna TP. Materiály ji kreslí transponovaně, s klasifikátorem v řádcích. Obě nesou stejnou informaci, čísla jsou 295, 105, 130 a 126.

Pokračování: [11-autotest.md](11-autotest.md)
