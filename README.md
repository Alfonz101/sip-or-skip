# Sip or Skip

Binární klasifikace pitnosti vody z devíti fyzikálně-chemických parametrů vzorku.

![Voda](https://media2.giphy.com/media/v1.Y2lkPTc5MGI3NjExODJnMGQ2ZDRrMG80N3Vsc28zcTlycWpyMzVhMzRpZ3psbWJibmNtZiZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/m5of6ouIA4TFm/giphy.gif)

## Data

[Water Potability](https://www.kaggle.com/datasets/adityakadiwal/water-potability) z Kaggle, 3276 vzorků, cílová proměnná `Potability` (0 nepitná, 1 pitná). Poměr tříd 60,99 ku 39,01.

## Obsah

1. **Data**
   - 1.1 Načtení a čištění dat: struktura datasetu, kontrola validity hodnot, rozbor chybějících hodnot
   - 1.2 Popis dat: `describe()` se šikmostí, histogramy, boxploty s tabulkou odlehlých hodnot, korelační heatmapa
2. **Příprava dat**: split se stratifikací, kontrola mediánů, pipeline pro doplnění a škálování
3. **Modely a tuning**
   - 3.1 Referenční podlaha a baseline: `DummyClassifier` a `LogisticRegression` v cross-validaci
   - 3.2 Náhodný les a hledání hyperparametrů: `RandomizedSearchCV`, porovnání před tuningem a po něm
4. **Porovnání a analýza chyb**: metriky a časy na testovací sadě, confusion matrix, rozložení predikovaných pravděpodobností, důležitost featur
5. **Závěr**: kontrola limitů u vzorků označených jako pitné, shrnutí výsledků


## Spuštění

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook water-drinkability-classification.ipynb
```

## Soubory

- `water-drinkability-classification.ipynb`: celá práce od načtení dat po závěr
- `data/water_potability.csv`: zdrojová data
- `requirements.txt`: použité knihovny

---

Tato práce byla vyhotovena za pomoci [generativní AI](https://claude.com/product/claude-code).
