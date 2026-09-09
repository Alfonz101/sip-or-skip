# 12 Kód řádek po řádku

Průchod všemi dvaceti kódovými buňkami notebooku `water-drinkability-classification.ipynb`. U každé buňky je nejprve kód, pak rozbor jednotlivých řádků a klíčových slov a nakonec důvod, proč je buňka napsaná právě takto.

Slouží k obhajobě kódu u tabule. Čísla ve výstupech jsou v [09-cisla.md](09-cisla.md), věcná rozhodnutí v [02-postup-a-rozhodnuti.md](02-postup-a-rozhodnuti.md).

**Tři konvence, které platí v celém notebooku:**

1. **Poslední výraz buňky se vykreslí.** Jupyter zobrazí hodnotu posledního výrazu buňky. Proto tabulky nekončí voláním `print`, ale samotným objektem `DataFrame`. Metoda, která vrací `None` (například `df.info()`), takto zobrazit nejde a musí být doplněna vlastním výpisem.
2. **Podtržítko na konci názvu atributu** (`best_params_`, `feature_importances_`) je konvence knihovny scikit-learn: takový atribut vznikne až při `fit`, před natrénováním neexistuje.
3. **`RANDOM_STATE` se předává všude**, kde je v algoritmu náhoda. Bez toho by každé spuštění dalo jiná čísla a práce by nebyla reprodukovatelná.

---

## Buňka 1 — importy a globální nastavení

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)
sns.set_style('whitegrid')

RANDOM_STATE = 42
DATA_PATH = 'data/water_potability.csv'
```

| Řádek | Rozbor |
|---|---|
| `import pandas as pd` | Knihovna pro tabulková data. Poskytuje typy `DataFrame` (dvourozměrná tabulka) a `Series` (jeden sloupec). `as pd` zavádí alias, aby se nemuselo psát celé jméno. |
| `import numpy as np` | Knihovna pro číselná pole. Pandas na ní stojí. V notebooku je použita přímo jen jednou, ve funkci `np.where`. |
| `import matplotlib.pyplot as plt` | `matplotlib` je vykreslovací knihovna, `pyplot` je její podmodul s funkcemi pro tvorbu obrázků. Tečka znamená přístup k podmodulu. |
| `import seaborn as sns` | Nadstavba nad matplotlib. Vykresluje statistické grafy (histogram, boxplot, heatmapu) jedním voláním a kreslí je do os matplotlib. |
| `pd.set_option('display.max_columns', None)` | Globální nastavení zobrazení. `None` zde neznamená nulu, ale absenci limitu. Bez toho pandas při deseti sloupcích výpis zkrátí a nahradí prostředek třemi tečkami. |
| `sns.set_style('whitegrid')` | Nastaví vzhled všech následujících grafů: bílé pozadí s mřížkou. Volá se jednou, platí do konce běhu. |
| `RANDOM_STATE = 42` | Konstanta se sídlem generátoru pseudonáhodných čísel. Velká písmena jsou konvence pro konstanty. Hodnota sama nemá význam, důležité je, že se nemění. |
| `DATA_PATH = 'data/water_potability.csv'` | Relativní cesta k datům, počítá se od složky, ve které notebook běží. Uložena v konstantě, aby se řetězec neopakoval. |

**Proč takto:** všechny importy knihoven pro práci s daty a grafy jsou v první buňce, aby bylo na jednom místě vidět, na čem práce stojí. Importy scikit-learn jsou záměrně až u buněk, kde se poprvé používají, protože tam dávají smysl v kontextu kroku.

---

## Buňka 2 — načtení dat

```python
df = pd.read_csv(DATA_PATH)
df.head()
```

| Řádek | Rozbor |
|---|---|
| `pd.read_csv(DATA_PATH)` | Načte soubor CSV do `DataFrame`. Výchozí chování: první řádek je hlavička s názvy sloupců, oddělovač je čárka, datové typy se odvodí z obsahu, prázdné pole se stane `NaN`. Zde vzniklo devět featur a cíl, vše `float64`. |
| `df.head()` | Vrátí prvních pět řádků. Slouží ke kontrole, že se soubor načetl správně a sloupce sedí. Je posledním výrazem buňky, takže se zobrazí. |

---

## Buňka 3 — přehled datových typů, duplicity a rozložení tříd

```python
df.info()
print(f'\nDuplicitní řádky: {df.duplicated().sum()}')

counts = df['Potability'].value_counts().reindex([0, 1])
pd.DataFrame({
    'počet': counts.values,
    'podíl_%': (counts / len(df) * 100).round(2).values,
}, index=['Nepitná (0)', 'Pitná (1)'])
```

| Řádek | Rozbor |
|---|---|
| `df.info()` | Vypíše počet řádků, seznam sloupců, u každého počet nechybějících hodnot a datový typ, a spotřebu paměti. Metoda tiskne přímo a vrací `None`, proto nemůže být posledním výrazem buňky. Z tohoto výpisu pochází zjištění 3276 řádků a tři sloupce s chybějícími hodnotami. |
| `f'...{výraz}...'` | Formátovací řetězec. Výraz ve složených závorkách se vyhodnotí a vloží do textu. |
| `\n` | Znak nového řádku. Odděluje výpis od bloku, který vytiskla `df.info()`. |
| `df.duplicated()` | Vrátí `Series` typu bool, `True` u řádku, který se v datech už dříve vyskytl. Výchozí `keep='first'` znamená, že první výskyt se za duplicitu nepovažuje. |
| `.sum()` | Součet přes bool hodnoty. `True` se sčítá jako 1, `False` jako 0, výsledkem je počet duplicit. Tento obrat se v notebooku opakuje. |
| `df['Potability']` | Výběr jednoho sloupce, vrací `Series`. |
| `.value_counts()` | Spočítá výskyty jednotlivých hodnot. Výchozí řazení je sestupně podle četnosti, tedy pořadí závisí na datech. |
| `.reindex([0, 1])` | Vynutí pevné pořadí řádků: nejdřív třída 0, pak 1. Bez toho by popisky `index=['Nepitná (0)', 'Pitná (1)']` mohly sednout na opačná čísla. |
| `pd.DataFrame({...}, index=[...])` | Sestaví tabulku ze slovníku, kde klíč je název sloupce a hodnota je obsah sloupce. `index` dodá popisky řádků. |
| `counts.values` | Vytáhne holé pole hodnot bez indexu. Je to nutné: kdyby se předala `Series` s indexem 0 a 1, pandas by hodnoty zarovnávala podle tohoto indexu a vlastní `index` s českými popisky by nesedl. |
| `counts / len(df) * 100` | Podíl v procentech. `len(df)` je počet řádků tabulky. Dělení `Series` číslem probíhá po prvcích. |
| `.round(2)` | Zaokrouhlení na dvě desetinná místa kvůli čitelnosti tabulky. |

**Proč takto:** buňka odpovídá na tři otázky nutné před jakýmkoli modelováním. Kolik je dat a jakého typu, nejsou v datech opakované řádky, a jak nevyvážené jsou třídy. Poměr 60,99 ku 39,01 je mírný nepoměr, který ospravedlňuje volbu F1 jako hlavní metriky a zároveň nevyžaduje převzorkování.

---

## Buňka 4 — chybějící hodnoty a kontrola rozsahů

```python
nan_columns = df.columns[df.isna().any()]
rows_with_nan = df.isna().any(axis=1)

print(f'Záporné hodnoty: {(df < 0).sum().sum()}, pH mimo rozsah 0 až 14: {((df["ph"] < 0) | (df["ph"] > 14)).sum()}')
print(f'Řádky s alespoň jednou chybějící hodnotou: {rows_with_nan.sum()} ({rows_with_nan.mean() * 100:.2f} %)')

pd.DataFrame({
    'chybí': df[nan_columns].isna().sum(),
    'chybí_%': (df[nan_columns].isna().mean() * 100).round(2),
    'u nepitných_%': (df.loc[df['Potability'] == 0, nan_columns].isna().mean() * 100).round(2),
    'u pitných_%': (df.loc[df['Potability'] == 1, nan_columns].isna().mean() * 100).round(2),
})
```

| Řádek | Rozbor |
|---|---|
| `df.isna()` | Vrátí tabulku stejného tvaru vyplněnou hodnotami bool, `True` tam, kde chybí hodnota. |
| `.any()` | Logické „alespoň jeden“. Bez argumentu pracuje po sloupcích (`axis=0`), takže vrátí pro každý sloupec `True`, pokud v něm něco chybí. |
| `df.columns[maska]` | Indexace seznamu názvů sloupců bool maskou. Zůstanou jen názvy, kde je `True`. Vzniknou tři názvy: `ph`, `Sulfate`, `Trihalomethanes`. |
| `.any(axis=1)` | Totéž po řádcích. `axis=1` znamená, že se agreguje napříč sloupci a výsledek má jednu hodnotu na řádek. |
| `(df < 0)` | Porovnání celé tabulky s číslem po prvcích. Hodnoty `NaN` dají při porovnání `False`, takže chybějící údaje výsledek nezkreslí. |
| `.sum().sum()` | První součet agreguje po sloupcích a vrátí `Series`, druhý sečte tuto `Series` na jedno číslo. Celkový počet záporných hodnot je 0. |
| `(df["ph"] < 0) \| (df["ph"] > 14)` | Prvková disjunkce dvou bool `Series`. Používá se `\|`, ne `or`, protože `or` pracuje s jedinou pravdivostní hodnotou, ne s polem. Závorky kolem porovnání jsou povinné, protože `\|` má v Pythonu vyšší prioritu než porovnávací operátory. |
| `rows_with_nan.mean()` | Průměr z bool hodnot je přímo podíl `True`. Vynásobeno stem dává procenta. |
| `:.2f` | Formátovací předpis uvnitř f-stringu: desetinné číslo na dvě místa. |
| `df[nan_columns]` | Výběr podmnožiny sloupců seznamem názvů. |
| `df.loc[podmínka, sloupce]` | `.loc` je indexace podle popisků. První pozice vybírá řádky, zde bool maskou, druhá sloupce. `df['Potability'] == 0` je maska nepitných vzorků. |

**Proč takto:** poslední dva sloupce tabulky jsou jádro buňky. Porovnávají míru chybění zvlášť u pitných a nepitných vzorků. Rozdíl nepřesahuje 1,87 procentního bodu, takže chybění nenese informaci o cílové proměnné. To je argument pro imputaci: kdyby se řádky s `NaN` zahodily, přišlo by se o 38,61 % dat bez jakéhokoli zisku. Kontrola záporných hodnot a rozsahu pH ověřuje, že v datech nejsou nesmyslné údaje, které by bylo nutné čistit.

---

## Buňka 5 — popisná statistika se šikmostí

```python
features = [column for column in df.columns if column != 'Potability']

summary = df[features].describe().T
summary['šikmost'] = df[features].skew()
summary.columns = ['počet', 'průměr', 'směr. odchylka', 'min', '25 %', 'medián', '75 %', 'max', 'šikmost']
summary.round(2)
```

| Řádek | Rozbor |
|---|---|
| `[column for column in df.columns if column != 'Potability']` | Generátorová notace seznamu. Projde názvy sloupců a ponechá ty, které nejsou cílová proměnná. Vznikne seznam devíti featur používaný v celé sekci 1.2. |
| `.describe()` | Spočítá pro každý číselný sloupec počet nechybějících hodnot, průměr, směrodatnou odchylku, minimum, kvartily a maximum. |
| `.T` | Transpozice. Bez ní jsou featury ve sloupcích a statistiky v řádcích, což se při devíti featurách špatně čte. Po transpozici je jedna featura na řádek. |
| `summary['šikmost'] = df[features].skew()` | Přiřazení nového sloupce. `skew` počítá šikmost, tedy míru asymetrie rozdělení. Nula znamená symetrii, kladná hodnota delší pravý ocas. Přiřazení funguje, protože index `summary` (názvy featur) se shoduje s indexem výsledku `skew` a pandas hodnoty zarovná podle něj. |
| `summary.columns = [...]` | Přejmenování všech sloupců najednou přiřazením seznamu správné délky. Kód je anglicky, výstupní tabulka česky. |

**Proč takto:** tabulka slouží dvěma rozhodnutím. Směrodatné odchylky se pohybují od 0,78 u `Turbidity` po 8768,6 u `Solids`, tedy rozdíl čtyř řádů, což je důvod pro standardizaci. Šikmost nepřesahuje 0,62 a průměr se od mediánu liší nejvýš o 5,19 %, takže rozdělení jsou přibližně symetrická a není důvod pro logaritmickou transformaci.

---

## Buňka 6 — histogramy

```python
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, feature in zip(axes.flat, features):
    sns.histplot(df[feature], bins=40, ax=ax)
    ax.set_title(feature)
    ax.set_xlabel('hodnota')
    ax.set_ylabel('četnost')
fig.suptitle('Rozdělení hodnot featur')
fig.tight_layout()
plt.show()
```

| Řádek | Rozbor |
|---|---|
| `plt.subplots(3, 3, figsize=(14, 10))` | Vytvoří obrázek s mřížkou tří řádků a tří sloupců. Vrací dvojici: `fig` je celý obrázek, `axes` je dvourozměrné pole os. `figsize` je velikost v palcích. Devět polí přesně odpovídá devíti featurám. |
| `axes.flat` | Iterátor přes pole os zploštěné na jeden rozměr. Umožňuje procházet mřížku jedním cyklem místo dvou vnořených. |
| `zip(axes.flat, features)` | Spáruje osy s názvy featur. V každém průchodu je k dispozici jedna osa a jedna featura. |
| `sns.histplot(df[feature], bins=40, ax=ax)` | Vykreslí histogram. `bins=40` je pevný počet intervalů, aby byly grafy mezi sebou srovnatelné. `ax=ax` říká, do kterých os se má kreslit; bez toho by seaborn kreslil do aktivních os a všechny histogramy by skončily přes sebe. Chybějící hodnoty knihovna sama vynechá. |
| `ax.set_title` / `set_xlabel` / `set_ylabel` | Titulek a popisky os konkrétního podgrafu. |
| `fig.suptitle` | Nadřazený titulek celého obrázku. |
| `fig.tight_layout()` | Přepočítá rozestupy tak, aby se popisky sousedních podgrafů nepřekrývaly. |
| `plt.show()` | Vykreslí obrázek a uzavře ho, takže další buňka začíná s čistým plátnem. |

---

## Buňka 7 — boxploty a kvantifikace odlehlých hodnot

```python
fig, axes = plt.subplots(3, 3, figsize=(14, 8))
for ax, feature in zip(axes.flat, features):
    sns.boxplot(x=df[feature], ax=ax)
    ax.set_title(feature)
    ax.set_xlabel('hodnota')
fig.suptitle('Odlehlé hodnoty featur v původních jednotkách')
fig.tight_layout()
plt.show()

q1 = df[features].quantile(0.25)
q3 = df[features].quantile(0.75)
iqr = q3 - q1
outliers = (df[features] < q1 - 1.5 * iqr) | (df[features] > q3 + 1.5 * iqr)

print(f'Řádky s alespoň jednou odlehlou hodnotou: {outliers.any(axis=1).sum()} ({outliers.any(axis=1).mean() * 100:.2f} %)')
pd.DataFrame({
    'odlehlých': outliers.sum(),
    'podíl z naměřených_%': (outliers.sum() / df[features].notna().sum() * 100).round(2),
})
```

| Řádek | Rozbor |
|---|---|
| `sns.boxplot(x=df[feature], ax=ax)` | Krabicový graf. Předání dat jako `x` kreslí krabici vodorovně. Krabice sahá od prvního po třetí kvartil, čára uvnitř je medián, vousy sahají nejdál na vzdálenost 1,5 násobku mezikvartilového rozpětí a body za nimi jsou odlehlé hodnoty. |
| `df[features].quantile(0.25)` | Vrátí `Series` s prvním kvartilem pro každý sloupec. Analogicky `0.75` pro třetí. |
| `iqr = q3 - q1` | Mezikvartilové rozpětí. Odečítání dvou `Series` probíhá po prvcích se zarovnáním podle indexu, tedy podle názvů featur. |
| `(df[features] < q1 - 1.5 * iqr)` | Porovnání tabulky se `Series`. Pandas `Series` rozšíří na všechny řádky a porovnává každý sloupec proti odpovídající hodnotě podle názvu. Vzniká bool tabulka. |
| `\|` | Prvková disjunkce dolní a horní meze. Výsledek `outliers` má `True` u každé odlehlé hodnoty. Koeficient 1,5 je standardní Tukeyho volba. |
| `outliers.any(axis=1)` | Řádek s alespoň jednou odlehlou hodnotou. |
| `df[features].notna().sum()` | Počet naměřených, tedy nechybějících hodnot ve sloupci. Slouží jako jmenovatel podílu. |

**Proč takto:** jmenovatel je `notna().sum()`, ne počet řádků. `NaN` se při porovnání nikdy nevyhodnotí jako odlehlá hodnota, takže dělení celkovým počtem řádků by u sloupce s 781 chybějícími hodnotami podíl uměle snížilo. Výsledek 366 odlehlých hodnot v 325 řádcích, tedy 9,92 %, je důvodem, proč se odlehlé hodnoty neodstraňují: jde o fyzikálně možné koncentrace, ne o chyby měření, a náhodný les je vůči nim odolný, protože dělí podle pořadí hodnot.

---

## Buňka 8 — korelační heatmapa

```python
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title('Korelační matice featur a cílové proměnné')
plt.show()
```

| Řádek | Rozbor |
|---|---|
| `plt.subplots(figsize=(9, 7))` | Bez čísel mřížky vytvoří jediné osy. Vrací `fig` a jedny `ax`. |
| `df.corr()` | Pearsonův korelační koeficient pro každou dvojici sloupců, včetně cílové proměnné. Měří sílu lineárního vztahu v rozsahu −1 až 1. Každá dvojice se počítá z řádků, kde jsou obě hodnoty naměřené. |
| `annot=True` | Vypíše číselnou hodnotu do každého políčka. |
| `fmt='.2f'` | Formát vypsaných čísel, dvě desetinná místa. |
| `cmap='coolwarm'` | Divergentní barevná škála, modrá pro záporné, červená pro kladné hodnoty. |
| `center=0` | Střed škály na nule, takže nulová korelace je bílá. |
| `vmin=-1, vmax=1` | Pevné meze škály. Bez nich by se rozsah odvodil z dat a slabé korelace by dostaly sytou barvu, což by výsledek opticky nafouklo. |
| `square=True` | Políčka jsou čtvercová. |

**Proč takto:** graf odpovídá na dvě otázky. Nejvyšší korelace mezi dvojicí featur je 0,17, takže featury nejsou navzájem redundantní a žádná se nevyřazuje. Nejvyšší korelace featury s cílem je 0,034, což je první ze tří nezávislých důkazů slabého signálu v datech.

---

## Buňka 9 — rozdělení dat na trénovací a testovací sadu

```python
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

X = df.drop(columns='Potability')
y = df['Potability']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

pd.DataFrame({
    'vzorků': [len(y_train), len(y_test)],
    'pitných': [y_train.sum(), y_test.sum()],
    'podíl pitných_%': [round(y_train.mean() * 100, 2), round(y_test.mean() * 100, 2)],
}, index=['Trénovací', 'Testovací'])
```

| Řádek | Rozbor |
|---|---|
| `from ... import ...` | Import konkrétního jména z modulu, takže se pak píše `Pipeline`, ne `sklearn.pipeline.Pipeline`. |
| `df.drop(columns='Potability')` | Vrátí kopii tabulky bez cílového sloupce. Původní `df` zůstává nezměněno, `drop` needituje na místě. Vznikne matice featur `X`. |
| `y = df['Potability']` | Vektor cílů, hodnoty 0 a 1. Velké `X` a malé `y` je konvence: matice velkým písmenem, vektor malým. |
| `train_test_split(...)` | Rozdělí data na trénovací a testovací část. Vrací čtyři objekty v pevném pořadí: featury trénovací, featury testovací, cíle trénovací, cíle testovací. Záměna pořadí je typická chyba. |
| `test_size=0.2` | Pětina dat do testovací sady. Při 3276 řádcích vznikne 2620 a 656 vzorků. |
| `stratify=y` | Rozdělení zachová poměr tříd v obou částech. Bez toho by náhoda poměr posunula a metriky by nebyly srovnatelné. Výsledek: 39,01 % a 39,02 % pitných. |
| `random_state=RANDOM_STATE` | Sídlo pro zamíchání před rozdělením. Zaručuje, že opakované spuštění dá stejné rozdělení. |
| `y_train.sum()` | Součet nul a jedniček je počet pitných vzorků. |
| `y_train.mean()` | Průměr binárního vektoru je podíl jedniček. |

**Proč takto:** rozdělení je **první** krok po popisné analýze a předchází jakémukoli fitování. Kdyby se medián pro imputaci nebo průměr pro škálování počítal z celých dat, přeteklo by do trénování info o testovací sadě a výsledek by byl optimisticky zkreslený. Tomu se říká data leakage.

---

## Buňka 10 — kontrola mediánů

```python
medians = pd.DataFrame({
    'medián z trénovací sady': X_train.median(),
    'medián z celého datasetu': X.median(),
})
medians['rozdíl'] = medians.iloc[:, 0] - medians.iloc[:, 1]
medians.loc[nan_columns].round(4)
```

| Řádek | Rozbor |
|---|---|
| `X_train.median()` | Medián každého sloupce trénovací sady, tedy přesně hodnoty, kterými bude imputer doplňovat. Medián `NaN` sám vynechává. |
| `X.median()` | Medián z celých dat, tedy hodnota, která by vznikla při chybném postupu s imputací před rozdělením. |
| `medians.iloc[:, 0]` | Indexace podle **pozice**, ne podle popisku. Dvojtečka znamená všechny řádky, `0` první sloupec. Používá se `iloc`, protože popisky sloupců jsou dlouhé české řetězce. |
| `medians.loc[nan_columns]` | Výběr řádků podle popisků. `nan_columns` je seznam tří sloupců s chybějícími hodnotami spočítaný v buňce 4, ostatních featur se imputace netýká. |

**Proč takto:** buňka není nutná pro funkci modelu, dokládá dodržení postupu. Rozdíly jsou nejvýš 0,0568, takže fitování imputeru jen na trénovací sadě výsledek prakticky nemění. Přesto je to jediný správný postup, protože jeho správnost se nesmí odvíjet od toho, jak velký rozdíl zrovna vyšel.

---

## Buňka 11 — pipeline a ověření zpracovaných dat

```python
def build_pipeline(model):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', model),
    ])


preprocessing = build_pipeline('passthrough').fit(X_train)
train_prepared = pd.DataFrame(preprocessing.transform(X_train), columns=X.columns)
test_prepared = pd.DataFrame(preprocessing.transform(X_test), columns=X.columns)

print(f'Chybějící hodnoty po zpracování: {train_prepared.isna().sum().sum()} v trénovací, {test_prepared.isna().sum().sum()} v testovací sadě')

pd.DataFrame({
    'průměr train': train_prepared.mean(),
    'sm. odchylka train': train_prepared.std(),
    'průměr test': test_prepared.mean(),
    'sm. odchylka test': test_prepared.std(),
}).round(3)
```

| Řádek | Rozbor |
|---|---|
| `def build_pipeline(model):` | Definice funkce s jedním parametrem. Vrací novou pipeline pokaždé, když se zavolá, takže se stavy jednotlivých modelů nemíchají. |
| `Pipeline([...])` | Zřetězení kroků. Argumentem je seznam dvojic `(název, objekt)`. Při `fit` se volá `fit_transform` na všech krocích kromě posledního a `fit` na posledním, při `predict` se data protáhnou kroky `transform` a předají poslednímu kroku. |
| `'imputer'`, `'scaler'`, `'model'` | Názvy kroků. Nejsou dekorace: používají se v `named_steps` a jako předpona v mřížce hyperparametrů, kde `model__n_estimators` znamená parametr `n_estimators` kroku `model`. Oddělovač je **dvojité** podtržítko. |
| `SimpleImputer(strategy='median')` | Doplňuje chybějící hodnoty. Při `fit` si zapamatuje medián každého sloupce, při `transform` jím nahradí `NaN`. Medián je odolný vůči odlehlým hodnotám, na rozdíl od průměru. |
| `StandardScaler()` | Standardizace. Při `fit` si zapamatuje průměr a směrodatnou odchylku sloupce, při `transform` spočítá $(x - \mu) / \sigma$. Po zpracování má každá featura průměr 0 a odchylku 1. |
| `build_pipeline('passthrough')` | Řetězec `'passthrough'` je ve scikit-learn zvláštní hodnota kroku, který data propustí beze změny. Umožňuje použít tutéž funkci k získání samotného preprocessingu bez modelu. |
| `.fit(X_train)` | Naučí imputer mediány a scaler průměry a odchylky, a to **výhradně z trénovací sady**. |
| `preprocessing.transform(X_test)` | Aplikuje na testovací sadu hodnoty naučené z trénovací. Volání `fit` na testu by bylo přesně to leakage, kterému se má předejít. |
| `pd.DataFrame(..., columns=X.columns)` | `transform` vrací pole numpy bez názvů sloupců. Obalení do `DataFrame` s původními názvy vrací výstupu čitelnost. |
| `.isna().sum().sum()` | Kontrola, že po imputaci nezůstala jediná chybějící hodnota. Vychází 0 v obou sadách. |

**Proč takto:** `ColumnTransformer` se nepoužívá, protože všech devět featur je numerických a prochází stejným zpracováním, takže by přidal složitost bez užitku. Výstupní tabulka je důkaz správnosti: trénovací sada má průměry 0 a odchylky 1, testovací se od toho mírně liší (průměry −0,106 až 0,076, odchylky 0,949 až 1,037), právě protože scaler testovací data nikdy neviděl.

**Detail k odchylce:** `StandardScaler` dělí odchylkou počítanou s dělitelem $n$, zatímco `Series.std()` v pandas používá výchozí dělitel $n-1$. Odchylka na trénovací sadě proto nevyjde přesně 1,000, ale zanedbatelně výš.

---

## Buňka 12 — nastavení cross-validace a hodnotící funkce

```python
import time

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = {
    'f1': 'f1',
    'accuracy': 'accuracy',
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': 'recall',
    'roc_auc': 'roc_auc',
}


def evaluate_cv(model):
    scores = cross_validate(build_pipeline(model), X_train, y_train, cv=cv, scoring=SCORING)
    return {
        'F1': scores['test_f1'].mean(),
        'accuracy': scores['test_accuracy'].mean(),
        'precision': scores['test_precision'].mean(),
        'recall': scores['test_recall'].mean(),
        'ROC-AUC': scores['test_roc_auc'].mean(),
        'čas fitu [s]': scores['fit_time'].mean(),
    }
```

| Řádek | Rozbor |
|---|---|
| `import time` | Standardní modul, potřebný kvůli `time.perf_counter()` pro měření časů. |
| `StratifiedKFold(n_splits=5, ...)` | Generátor rozdělení pro cross-validaci. Rozdělí trénovací sadu na pět dílů se zachovaným poměrem tříd. Model se pak pětkrát trénuje na čtyřech dílech a hodnotí na pátém. |
| `shuffle=True` | Zamíchá data před rozdělením. Bez toho by se díly braly v pořadí, v jakém řádky leží, což by při jakémkoli uspořádání dat výsledek zkreslilo. |
| `random_state` u `StratifiedKFold` | Má význam jen ve spojení s `shuffle=True`. Zaručuje, že všechny modely dostanou identická rozdělení a jsou tedy porovnatelné. |
| `SCORING` jako slovník | Umožňuje spočítat několik metrik v jednom průchodu. Klíč je název, hodnota je metrika. |
| `'f1'`, `'accuracy'`, `'recall'`, `'roc_auc'` | Řetězcové zkratky vestavěných metrik scikit-learn. |
| `make_scorer(precision_score, zero_division=0)` | Vytvoří metriku z funkce, aby šel předat argument `zero_division`. Pokud model nepredikuje ani jeden pozitivní vzorek, jmenovatel precision je nula a hodnota není definovaná. `zero_division=0` určuje, že se v takovém případě dosadí 0. Přesně to nastává u většinové třídy i u logistické regrese. |
| `cross_validate(...)` | Provede celou cross-validaci. Klíčové je, že v každém foldu vytvoří **čerstvou kopii pipeline** a fituje ji jen na trénovací části foldu. Imputer i scaler se tak učí pokaždé znovu z jiných dat a leakage nevzniká ani uvnitř cross-validace. |
| `build_pipeline(model)` uvnitř volání | Nová pipeline při každém hodnocení, takže žádný model nezdědí stav z předchozího. |
| `scores['test_f1']` | Návratový slovník má pro každou metriku klíč s předponou `test_` a v něm pole pěti hodnot, po jedné za fold. Dále obsahuje `fit_time` a `score_time`. |
| `.mean()` | Průměr přes pět foldů. Jedno číslo na metriku je stabilnější odhad než výsledek jediného rozdělení. |

**Proč takto:** funkce `evaluate_cv` sjednocuje hodnocení. Každý model projde naprosto stejným postupem se stejnými foldy, takže rozdíly v tabulce jdou na vrub modelu, ne odlišné metodice. Testovací sada se v této fázi nepoužívá vůbec.

---

## Buňka 13 — referenční podlaha a baseline

```python
baseline_results = pd.DataFrame([
    evaluate_cv(DummyClassifier(strategy='most_frequent')),
    evaluate_cv(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
], index=['Většinová třída', 'Logistická regrese'])

baseline_results.round(3)
```

| Řádek | Rozbor |
|---|---|
| `pd.DataFrame([slovník, slovník])` | Ze seznamu slovníků vznikne tabulka: každý slovník je jeden řádek, klíče se stanou názvy sloupců. `evaluate_cv` vrací právě slovník, takže tvary sedí. |
| `DummyClassifier(strategy='most_frequent')` | Není model, ale měřítko. Zjistí, která třída je v trénovacích datech častější, a pak ji vždycky predikuje. Featury ignoruje. Jeho accuracy 0,610 je podlaha, nad kterou musí skutečný model prokázat přínos. |
| `LogisticRegression(...)` | Lineární baseline. Spočítá vážený součet featur a protáhne ho sigmoidou na pravděpodobnost. |
| `max_iter=1000` | Horní mez iterací optimalizátoru. Výchozí hodnota 100 zde nestačí ke konvergenci a knihovna by vypsala varování. |
| `random_state` u `LogisticRegression` | Předává se pro jistotu reprodukovatelnosti; při výchozím řešiči `lbfgs` je optimalizace deterministická. |

**Proč takto:** obě F1 vycházejí 0,000, protože ani jeden klasifikátor nikdy neoznačí vzorek za pitný. U logistické regrese je nejvyšší predikovaná pravděpodobnost 0,4797, tedy pod prahem 0,5. Je to hlavní důkaz, proč accuracy nestačí jako metrika: 0,610 vypadá přijatelně, ale patří klasifikátoru, který nenajde ani jeden pitný vzorek.

---

## Buňka 14 — náhodný les a hledání hyperparametrů

```python
param_distributions = {
    'model__n_estimators': [100, 200, 400, 600],
    'model__max_depth': [None, 5, 10, 15, 20],
    'model__min_samples_split': [2, 5, 10, 20],
    'model__min_samples_leaf': [1, 2, 4, 8],
    'model__max_features': ['sqrt', 'log2', None],
    'model__class_weight': [None, 'balanced'],
}

search = RandomizedSearchCV(
    build_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
    param_distributions=param_distributions,
    n_iter=30,
    scoring='f1',
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

start = time.perf_counter()
search.fit(X_train, y_train)
search_time = time.perf_counter() - start

print(f'Doba hledání: {search_time:.1f} s')
print(f'Nejlepší F1 v cross-validaci: {search.best_score_:.3f}')
pd.Series({key.replace('model__', ''): value for key, value in search.best_params_.items()}, name='hodnota').to_frame()
```

**Předpona `model__`** směruje hodnotu na krok pipeline pojmenovaný `model`. Bez ní by scikit-learn hledal parametr `n_estimators` na samotné pipeline, kde neexistuje.

| Hyperparametr | Co řídí |
|---|---|
| `n_estimators` | Počet stromů v lese. Víc stromů znamená stabilnější průměr predikcí a delší trénování, přeučení nezpůsobuje. |
| `max_depth` | Maximální hloubka stromu. `None` znamená růst, dokud jsou listy čisté nebo dokud nezabrání jiné omezení. |
| `min_samples_split` | Minimální počet vzorků v uzlu, aby se směl dál dělit. |
| `min_samples_leaf` | Minimální počet vzorků v listu. Vyšší hodnota vyhlazuje predikce, je to hlavní páka proti přeučení. |
| `max_features` | Kolik náhodně vybraných featur se zvažuje při každém dělení. `'sqrt'` je odmocnina z počtu, `'log2'` dvojkový logaritmus, `None` všechny. Právě tento parametr dělá z bagging ansámblu náhodný les, protože rozkoreluje stromy mezi sebou. Pro devět featur dávají `'sqrt'` i `'log2'` shodně 3. |
| `class_weight` | `'balanced'` přiřadí třídám váhy nepřímo úměrné jejich četnosti, takže menšinová pitná třída dostane větší váhu. Zde 0,820 a 1,282. |

| Řádek | Rozbor |
|---|---|
| `RandomizedSearchCV(...)` | Prohledávání hyperparametrů losováním. Prvním argumentem je estimátor, zde celá pipeline, takže preprocessing se v každém foldu fituje znovu a leakage nevzniká ani při tuningu. |
| `n_iter=30` | Počet losovaných kombinací. Úplná mřížka má 4 · 5 · 4 · 4 · 3 · 2 = 1920 kombinací, tedy 9600 fitů. Losování třiceti z nich stojí 150 fitů, což je zhruba 30 sekund. |
| `scoring='f1'` | Podle čeho se vybírá nejlepší kombinace. Kdyby zde stálo `accuracy`, hledání by upřednostnilo model, který menšinovou třídu ignoruje. |
| `cv=cv` | Táž rozdělení jako u baseline, takže čísla jsou porovnatelná. |
| `n_jobs=-1` | Použije všechna dostupná jádra procesoru. Fity jsou na sobě nezávislé, takže se paralelizují bez vlivu na výsledek. |
| `time.perf_counter()` | Monotónní hodiny s vysokým rozlišením. Vrací počet sekund od blíže neurčeného počátku, takže smysl má jedině rozdíl dvou odečtů. |
| `search.fit(X_train, y_train)` | Spustí celé hledání. Po jeho skončení navíc, díky výchozímu `refit=True`, natrénuje nejlepší kombinaci znovu na celé trénovací sadě a uloží ji do `best_estimator_`. |
| `search.best_score_` | Průměrné F1 přes pět foldů u nejlepší kombinace, zde 0,559. |
| `{key.replace('model__', ''): value for key, value in ...}` | Generátorová notace slovníku. `best_params_.items()` dává dvojice název a hodnota, `replace` odstraní předponu, aby byla tabulka čitelná. |
| `pd.Series(..., name='hodnota').to_frame()` | Pojmenovaná `Series` převedená na jednosloupcovou tabulku, aby se vykreslila jako tabulka. |

---

## Buňka 15 — souhrnná tabulka cross-validace

```python
results = pd.concat([
    baseline_results,
    pd.DataFrame([
        evaluate_cv(RandomForestClassifier(random_state=RANDOM_STATE)),
        evaluate_cv(search.best_estimator_.named_steps['model']),
    ], index=['Náhodný les (výchozí)', 'Náhodný les po tuningu']),
])

results.round(3)
```

| Řádek | Rozbor |
|---|---|
| `pd.concat([...])` | Spojí tabulky pod sebe. Výchozí `axis=0` znamená skládání řádků. Vznikne jedna tabulka o čtyřech řádcích. |
| `RandomForestClassifier(random_state=RANDOM_STATE)` | Les s výchozím nastavením. Řádek slouží k izolaci přínosu tuningu od přínosu samotného modelu. |
| `search.best_estimator_.named_steps['model']` | `best_estimator_` je celá vyladěná pipeline, `named_steps` je slovníkový přístup ke krokům podle názvu, `['model']` vybere samotný náhodný les i s nalezenými hyperparametry. |
| `evaluate_cv(...)` nad ním | Model se vloží do čerstvé pipeline a projde toutéž cross-validací jako ostatní řádky. Fituje se přitom od začátku, takže dřívější natrénování nevadí. |

**Proč takto:** tabulka odděluje dva zdroje zlepšení. Přechod od logistické regrese k výchozímu lesu zvedne F1 z 0,000 na 0,453, což je zásluha nelineárního modelu. Tuning přidá dalších 0,106 na 0,559, z toho většinu způsobí `class_weight='balanced'`.

---

## Buňka 16 — finální vyhodnocení na testovací sadě

```python
from sklearn.metrics import (accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, precision_score, recall_score, roc_auc_score)

final_models = {
    'Většinová třída': DummyClassifier(strategy='most_frequent'),
    'Logistická regrese': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    'Náhodný les po tuningu': search.best_estimator_.named_steps['model'],
}

fitted = {}
rows = []
for name, model in final_models.items():
    pipeline = build_pipeline(model)

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    predict_time = time.perf_counter() - start

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    fitted[name] = (pipeline, y_pred, probabilities)

    rows.append({
        'F1': f1_score(y_test, y_pred),
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, probabilities),
        'čas trénování [s]': train_time,
        'čas predikce [ms]': predict_time * 1000,
    })

pd.DataFrame(rows, index=list(final_models)).round(3)
```

| Řádek | Rozbor |
|---|---|
| Import v kulatých závorkách | Závorky umožňují rozdělit dlouhý import na víc řádků. |
| `final_models` jako slovník | Název modelu je klíč, instance hodnota. Slovník zachovává pořadí vložení, takže řádky tabulky vyjdou v pořadí, ve kterém jsou modely zapsány. |
| `fitted = {}`, `rows = []` | Prázdné kontejnery. Do `fitted` se ukládají natrénované pipeline pro pozdější grafy, do `rows` řádky metrik. |
| `for name, model in final_models.items()` | `items()` vrací dvojice klíč a hodnota, rozbalené do dvou proměnných. |
| `build_pipeline(model)` | Znovu čerstvá pipeline. Trénuje se na celé trénovací sadě, ne na foldu. |
| `pipeline.fit(X_train, y_train)` | Naučí imputer, scaler i model. Čas mezi dvěma odečty `perf_counter` je doba trénování. |
| `pipeline.predict(X_test)` | Predikce tříd. Testovací data projdou imputerem a scalerem s parametry naučenými z tréninku a pak modelem. |
| `pipeline.predict_proba(X_test)` | Matice pravděpodobností, jeden řádek na vzorek, jeden sloupec na třídu. |
| `[:, 1]` | Indexace pole numpy: všechny řádky, druhý sloupec. Pořadí sloupců odpovídá atributu `classes_`, tedy `[0, 1]`, takže index 1 je pravděpodobnost pitné vody. |
| `fitted[name] = (pipeline, y_pred, probabilities)` | Uloží trojici do slovníku, aby se v dalších buňkách nemuselo znovu trénovat. |
| `f1_score(y_test, y_pred)` | Pořadí argumentů je vždy skutečnost, pak predikce. Prohození u nesymetrických metrik (precision a recall) vrátí jiná čísla. |
| `roc_auc_score(y_test, probabilities)` | Jediná metrika, která nedostává predikované třídy, ale pravděpodobnosti, protože měří kvalitu seřazení vzorků napříč všemi možnými prahy. |
| `predict_time * 1000` | Převod sekund na milisekundy. |
| `pd.DataFrame(rows, index=list(final_models))` | Iterace přes slovník dává klíče, takže `list(final_models)` je seznam názvů modelů v pořadí vložení. |

**Proč takto:** je to jediné místo, kde se sahá na testovací sadu, a to až po výběru modelu. Kdyby se testovací sada použila k rozhodování, přestala by měřit zobecnění. Časy jsou součástí zadání a ukazují cenu za lepší F1: náhodný les trénuje 1,7 s proti 0,005 s u regrese.

---

## Buňka 17 — matice záměn

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, name in zip(axes, ['Logistická regrese', 'Náhodný les po tuningu']):
    _, y_pred, _ = fitted[name]
    display = ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=['nepitná', 'pitná'])
    display.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(name)
    ax.set_xlabel('predikce')
    ax.set_ylabel('skutečnost')
fig.tight_layout()
plt.show()
```

| Řádek | Rozbor |
|---|---|
| `plt.subplots(1, 2, ...)` | Jeden řádek, dva sloupce. `axes` je jednorozměrné pole, takže `zip(axes, ...)` funguje bez `.flat`. |
| `_, y_pred, _ = fitted[name]` | Rozbalení trojice. Podtržítko je běžná konvence pro hodnotu, která se nepoužije; zde jsou to pipeline a pravděpodobnosti. |
| `confusion_matrix(y_test, y_pred)` | Matice záměn. Ve scikit-learn jsou v **řádcích skutečné** třídy a ve **sloupcích predikované**, s rozložením TN, FP v prvním řádku a FN, TP v druhém. Pro vyladěný les vychází 295, 105, 130, 126. |
| `ConfusionMatrixDisplay(...)` | Obal pro vykreslení matice. `display_labels` nahradí čísla tříd českými popisky. |
| `.plot(ax=ax, colorbar=False, cmap='Blues')` | Vykreslí do zadaných os. `colorbar=False` potlačí barevnou škálu, která by u dvou grafů vedle sebe jen zabírala místo. |
| `ax.set_xlabel('predikce')` a `set_ylabel('skutečnost')` | Popisky odpovídají uvedenému rozložení scikit-learn. |

**Pozor na notaci u zkoušky:** materiály kurzu používají matici otočenou, tedy v řádcích klasifikátor a ve sloupcích realitu. Čísla jsou stejná, jen transponovaná. Podrobnosti jsou v [04-metriky.md](04-metriky.md).

---

## Buňka 18 — rozložení predikovaných pravděpodobností

```python
forest_pipeline, forest_pred, forest_probabilities = fitted['Náhodný les po tuningu']
correct = forest_pred == y_test.values
outcome = np.where(correct, 'správně klasifikované', 'chybně klasifikované')

fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(x=forest_probabilities, hue=outcome, bins=30, multiple='stack', ax=ax)
ax.axvline(0.5, color='black', linestyle='--')
ax.set_title('Predikovaná pravděpodobnost pitnosti na testovací sadě')
ax.set_xlabel('predikovaná pravděpodobnost')
ax.set_ylabel('počet vzorků')
ax.get_legend().set_title('')
plt.show()

near_threshold = (forest_probabilities > 0.4) & (forest_probabilities < 0.6)
print(f'Rozsah predikovaných pravděpodobností: {forest_probabilities.min():.2f} až {forest_probabilities.max():.2f}')
print(f'Chybně klasifikovaných vzorků: {(~correct).sum()} z {len(y_test)} ({(~correct).mean() * 100:.1f} %)')
print(f'V pásmu 0,4 až 0,6 leží {near_threshold.sum()} vzorků, chybovost {(~correct)[near_threshold].mean() * 100:.1f} %')
print(f'Mimo toto pásmo leží {(~near_threshold).sum()} vzorků, chybovost {(~correct)[~near_threshold].mean() * 100:.1f} %')
```

| Řádek | Rozbor |
|---|---|
| `forest_pipeline, forest_pred, forest_probabilities = fitted[...]` | Rozbalení uložené trojice do tří proměnných. |
| `forest_pred == y_test.values` | Porovnání predikcí se skutečností po prvcích. `.values` převede `Series` na pole numpy, takže se porovnává **podle pozice**. Bez toho by pandas zarovnávala podle indexu, který po rozdělení dat není souvislý. |
| `np.where(podmínka, a, b)` | Prvková volba. Kde je `True`, vezme `a`, jinak `b`. Vznikne pole textových popisků, které se použije jako rozlišovací proměnná grafu. |
| `hue=outcome` | Barevné rozlišení podle hodnot v poli. Vzniknou dvě barevné skupiny. |
| `multiple='stack'` | Skupiny se v každém intervalu skládají na sebe, takže celková výška sloupce odpovídá počtu vzorků a je vidět podíl chyb. |
| `ax.axvline(0.5, color='black', linestyle='--')` | Svislá čára v místě rozhodovacího prahu. Přerušovaná, aby se nepletla s daty. |
| `ax.get_legend().set_title('')` | Odstraní titulek legendy, který by jinak nesl název proměnné. |
| `&` | Prvková konjunkce dvou bool polí. Opět s povinnými závorkami kolem porovnání. |
| `~correct` | Prvková negace bool pole, tedy maska chybně klasifikovaných vzorků. Používá se `~`, ne `not`, protože `not` pracuje s jedinou pravdivostní hodnotou. |
| `(~correct)[near_threshold]` | Indexace bool maskou: vybere chybnost jen u vzorků z pásma 0,4 až 0,6. Následný `.mean()` je podíl chyb v této podmnožině. |

**Proč takto:** graf ukazuje, proč je model slabý. Pravděpodobnosti se pohybují jen od 0,20 do 0,87 a shlukují se kolem prahu, takže model si téměř nikdy není jistý. V pásmu 0,4 až 0,6 leží 379 z 656 vzorků a chybovost je tam 42,7 %, tedy blízko náhodě, zatímco mimo pásmo klesá na 26,4 %. To potvrzuje, že featury nesou málo informace.

---

## Buňka 19 — důležitost featur

```python
importances = pd.Series(
    forest_pipeline.named_steps['model'].feature_importances_, index=X.columns
).sort_values()

fig, ax = plt.subplots(figsize=(8, 5))
importances.plot.barh(ax=ax)
ax.set_title('Důležitost featur ve vyladěném náhodném lese')
ax.set_xlabel('důležitost')
ax.set_ylabel('featura')
fig.tight_layout()
plt.show()

importances.sort_values(ascending=False).round(3).to_frame('důležitost')
```

| Řádek | Rozbor |
|---|---|
| `named_steps['model']` | Vytáhne z natrénované pipeline samotný náhodný les. |
| `.feature_importances_` | Atribut naučený při `fit`. Je to důležitost odvozená z poklesu nečistoty: pro každou featuru se sečte, o kolik dělení podle ní snížilo Gini index, váženo počtem vzorků v uzlu, a průměruje se přes stromy. Hodnoty jsou normované, jejich součet je 1. |
| `pd.Series(pole, index=X.columns)` | Pole je bez názvů, index dodá jména featur ve stejném pořadí, v jakém sloupce vstupovaly do modelu. |
| `.sort_values()` | Vzestupné seřazení. Je záměrné: `barh` kreslí první prvek dole, takže po vzestupném seřazení skončí nejdůležitější featura nahoře. |
| `importances.plot.barh(ax=ax)` | Vodorovný sloupcový graf přímo z pandas. Vodorovná orientace se volí proto, že názvy featur jsou dlouhé. |
| `.sort_values(ascending=False)` | Pro tabulku se pořadí obrací, aby nejdůležitější featura byla první. |
| `.to_frame('důležitost')` | Převede `Series` na tabulku s jedním pojmenovaným sloupcem. |

**Proč takto:** při devíti featurách by rovnoměrné rozdělení dalo každé 0,111. Skutečné hodnoty leží mezi 0,081 a 0,154, tedy poměr nejsilnější ku nejslabší je jen 1,9. Žádná featura nedominuje a žádná není zbytečná, což je další doklad slabého signálu, ne argument pro výběr featur.

---

## Buňka 20 — kontrola hygienických limitů u pitných vzorků

```python
potable = df[df['Potability'] == 1]

pd.DataFrame({
    'limit': ['TDS do 1000 mg/l', 'chloraminy do 4 ppm', 'pH v rozsahu 6,5 až 8,5'],
    'porušuje': [
        (potable['Solids'] > 1000).sum(),
        (potable['Chloramines'] > 4).sum(),
        ((potable['ph'] < 6.5) | (potable['ph'] > 8.5)).sum(),
    ],
    'z naměřených': [
        potable['Solids'].notna().sum(),
        potable['Chloramines'].notna().sum(),
        potable['ph'].notna().sum(),
    ],
})
```

| Řádek | Rozbor |
|---|---|
| `df[df['Potability'] == 1]` | Filtrace řádků bool maskou. Zůstane 1278 vzorků označených jako pitné. |
| `(potable['Solids'] > 1000).sum()` | Počet vzorků nad limitem. Meze 1000 mg/l, 4 ppm a rozsah pH 6,5 až 8,5 pocházejí z popisu datasetu. |
| `.notna().sum()` | Počet vzorků, u kterých je daná veličina vůbec naměřena. Slouží jako jmenovatel, protože u `ph` chybí 491 hodnot a porovnání je nezapočítá. |

**Proč takto:** buňka uzavírá práci věcným zjištěním. Z 1278 vzorků označených za pitné jich 1277 překračuje limit TDS a 1242 limit chloraminů. Kdyby label vznikl z těchto featur podle citovaných norem, taková čísla by vzniknout nemohla. Vysvětluje to strop kolem 0,65 accuracy: chyba není v modelu ani v postupu, ale v tom, že cílová proměnná není z dostupných featur odvoditelná.

---

## Deset otázek ke kódu, které mohou padnout

| Otázka | Odpověď |
|---|---|
| Proč je rozdělení dat před pipeline? | Aby se medián imputace a parametry škálování počítaly jen z trénovacích dat. Jinak vzniká data leakage. |
| Proč `Pipeline`, a ne postupné volání transformerů? | Protože v cross-validaci a při tuningu se preprocessing musí fitovat v každém foldu znovu. Pipeline to zajistí sama. |
| Co dělá `'passthrough'`? | Je to krok pipeline, který data propustí beze změny. Umožňuje použít `build_pipeline` i k získání samotného preprocessingu. |
| Proč `make_scorer` u precision? | Kvůli `zero_division=0`. Když model nepredikuje žádný pozitivní vzorek, precision je nedefinovaná a bez tohoto argumentu vzniká varování. |
| Co znamená `model__` v mřížce parametrů? | Předponu s názvem kroku pipeline a dvojité podtržítko jako oddělovač. Směruje hodnotu na parametr modelu uvnitř pipeline. |
| Proč `RandomizedSearchCV`, a ne `GridSearchCV`? | Úplná mřížka má 1920 kombinací, tedy 9600 fitů. Losování třiceti kombinací stojí 150 fitů a při šesti parametrech najde srovnatelné optimum. |
| Proč `[:, 1]` u `predict_proba`? | Metoda vrací sloupec na každou třídu v pořadí atributu `classes_`. Index 1 je pravděpodobnost třídy 1, tedy pitné vody. |
| Proč `roc_auc_score` dostává pravděpodobnosti? | Protože měří kvalitu seřazení vzorků přes všechny možné prahy, ne kvalitu jednoho konkrétního rozhodnutí. |
| Proč `y_test.values` při porovnání s predikcemi? | Aby se porovnávalo podle pozice. `Series` by se zarovnávala podle indexu, který po rozdělení není souvislý. |
| Proč se dělí `notna().sum()`, a ne `len(df)`? | Protože `NaN` se v porovnání nikdy nevyhodnotí jako `True`, takže by chybějící hodnoty podíl uměle snižovaly. |

---

Zpět na rozcestník: [ZKOUSKA.md](ZKOUSKA.md)
