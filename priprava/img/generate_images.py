"""Generuje obrázky pro priprava/14-vyklad-u-zkousky.md.

Spuštění z kořene repozitáře:
    ./.venv/Scripts/python.exe priprava/img/generate_images.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score

RANDOM_STATE = 42
OUT = Path(__file__).parent
ROOT = OUT.parent.parent

NEG = '#4C72B0'
POS = '#DD8452'
BOX = '#eaf1f8'
EDGE = '#33506b'
BAD = '#c0392b'
GOOD = '#2e7d32'
GREY = '#8a949e'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
    'axes.grid': False,
})


def czech(value, decimals=3, sign=False):
    text = f'{value:+.{decimals}f}' if sign else f'{value:.{decimals}f}'
    return text.replace('.', ',')


def blank(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')


def box(ax, x, y, w, h, text, fc=BOX, ec=EDGE, fs=9, weight='normal'):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.006,rounding_size=0.012',
                                fc=fc, ec=ec, lw=1.1, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, fontweight=weight, zorder=3)


def arrow(ax, x1, y1, x2, y2, color=EDGE, lw=1.1):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=11, color=color, lw=lw, zorder=1))


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print('ulozeno', name)


df = pd.read_csv(ROOT / 'data' / 'water_potability.csv')
features = [c for c in df.columns if c != 'Potability']
X, y = df[features], df['Potability']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def build_pipeline(model):
    return Pipeline([('imputer', SimpleImputer(strategy='median')),
                     ('scaler', StandardScaler()),
                     ('model', model)])


logreg = build_pipeline(
    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)).fit(X_train, y_train)
forest = build_pipeline(RandomForestClassifier(
    n_estimators=400, min_samples_leaf=8, max_features='log2',
    class_weight='balanced', random_state=RANDOM_STATE)).fit(X_train, y_train)

p_logreg = logreg.predict_proba(X_test)[:, 1]
p_forest = forest.predict_proba(X_test)[:, 1]
z_logreg = logreg.decision_function(X_test)
weights = pd.Series(logreg.named_steps['model'].coef_[0], index=features)
bias = logreg.named_steps['model'].intercept_[0]


def fig_postup():
    fig, ax = plt.subplots(figsize=(12, 2.8))
    blank(ax)
    steps = [
        '1. Prozkoumat data\nrozsahy, chybějící hodnoty,\nkorelace',
        '2. Rozdělit data\n80 : 20\nse stratifikací',
        '3. Postavit pipeline\nmedián → standardizace\n→ model',
        '4. Porovnat modely\n5násobná cross-validace\nna trénovací sadě',
        '5. Vyhodnotit\njednou, na testovací\nsadě',
    ]
    w, h, y0 = 0.175, 0.44, 0.40
    for i, text in enumerate(steps):
        x = 0.01 + i * 0.199
        box(ax, x, y0, w, h, text, fs=8.5)
        if i < 4:
            arrow(ax, x + w + 0.004, y0 + h / 2, x + w + 0.02, y0 + h / 2)
    ax.plot([0.203, 0.203], [0.28, 0.92], color=BAD, lw=1.2, ls='--')
    ax.text(0.21, 0.16,
            'Od této čáry doprava se z dat počítají hodnoty pro model (medián, průměr, odchylka).\n'
            'Musí vzniknout jen z trénovací části, jinak jde o data leakage.',
            fontsize=8.5, color=BAD, va='center', ha='left')
    ax.set_title('Postup práce v pěti krocích', fontsize=11, fontweight='bold')
    save(fig, '00-postup-prace.png')


def fig_korelace():
    corr = df.corr()['Potability'].drop('Potability').sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [POS if v > 0 else NEG for v in corr.values]
    ax.barh(corr.index, corr.values, color=colors)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_xlim(-0.45, 0.45)
    ax.axvspan(-0.3, 0.3, color=GREY, alpha=0.12)
    ax.text(0, -1.3, 'pásmo, ve kterém se o lineárním vztahu nedá mluvit',
            ha='center', fontsize=8.5, color=GREY)
    for name, value in corr.items():
        ax.text(value + (0.012 if value > 0 else -0.012), name, czech(value, 3),
                va='center', ha='left' if value > 0 else 'right', fontsize=8)
    ax.set_title('Korelace featur s cílovou proměnnou Potability',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Pearsonův korelační koeficient')
    ax.grid(axis='x', alpha=0.3)
    save(fig, '01-korelace-s-cilem.png')


def fig_prekryv():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    sample = df.dropna(subset=['Sulfate', 'ph']).sample(900, random_state=RANDOM_STATE)
    for label, color, name in [(0, NEG, 'nepitná (0)'), (1, POS, 'pitná (1)')]:
        part = sample[sample['Potability'] == label]
        axes[0].scatter(part['Sulfate'], part['ph'], s=12, alpha=0.55, color=color, label=name)
    axes[0].set_xlabel('Sulfate [mg/l]')
    axes[0].set_ylabel('ph')
    axes[0].set_title('Dvě featury, obě třídy naráz', fontsize=10.5)
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    for label, color, name in [(0, NEG, 'nepitná (0)'), (1, POS, 'pitná (1)')]:
        axes[1].hist(df.loc[df['Potability'] == label, 'Solids'], bins=45, density=True,
                     alpha=0.5, color=color, label=name)
    axes[1].set_xlabel('Solids [ppm]')
    axes[1].set_ylabel('hustota')
    axes[1].set_title('Featura s nejvyšší korelací (0,034) po třídách', fontsize=10.5)
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)

    fig.suptitle('Rozdělení obou tříd se překrývají téměř úplně',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()
    save(fig, '02-prekryv-trid.png')


def fig_schema_logreg():
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    blank(ax)
    order = weights.abs().sort_values(ascending=False).index
    ys = np.linspace(0.88, 0.10, len(order))
    for name, yy in zip(order, ys):
        box(ax, 0.02, yy - 0.035, 0.20, 0.07, name, fs=8.5)
        arrow(ax, 0.225, yy, 0.435, 0.50, color=GREY, lw=0.9)
        ax.text(0.30, yy + (0.030 if yy > 0.49 else -0.030) * 0.9,
                czech(weights[name], 4, sign=True), fontsize=7.6, color=EDGE, ha='center')
    box(ax, 0.44, 0.43, 0.10, 0.14, 'Σ\nvážený\nsoučet', fs=9)
    box(ax, 0.42, 0.20, 0.14, 0.09, 'posun b = {}'.format(czech(bias, 4)), fs=8, fc='#f6ece2')
    arrow(ax, 0.49, 0.295, 0.49, 0.425)
    arrow(ax, 0.545, 0.50, 0.60, 0.50)
    box(ax, 0.60, 0.43, 0.13, 0.14, 'sigmoida\nσ(z)', fs=9)
    arrow(ax, 0.735, 0.50, 0.79, 0.50)
    box(ax, 0.79, 0.43, 0.16, 0.14, 'práh\np ≥ 0,5 ?', fs=9, fc='#f6ece2')
    ax.text(0.49, 0.615, 'z = w₁x₁ + … + w₉x₉ + b', fontsize=9.5, ha='center', color=EDGE)
    ax.text(0.665, 0.375, 'p ∈ (0, 1)', fontsize=8.5, ha='center', color=EDGE)
    ax.text(0.87, 0.335, 'ano → pitná (1)\nne → nepitná (0)', fontsize=8.5,
            ha='center', color=EDGE)
    ax.text(0.87, 0.16, 'zde nejvyšší dosažené p = {}\npráh nepřekročí ani jeden vzorek'.format(
        czech(p_logreg.max(), 4)), fontsize=8.5, ha='center', color=BAD)
    ax.text(0.12, 0.955, '9 featur', fontsize=9.5, ha='center', fontweight='bold')
    ax.text(0.31, 0.955, 'naučené váhy', fontsize=9.5, ha='center', fontweight='bold')
    ax.set_title('Logistická regrese: z devíti čísel jedno skóre, ze skóre pravděpodobnost',
                 fontsize=11, fontweight='bold')
    save(fig, '03-schema-logisticke-regrese.png')


def fig_sigmoida():
    z = np.linspace(-6, 6, 600)
    p = 1 / (1 + np.exp(-z))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(z, p, color=EDGE, lw=2)
    ax.axhline(0.5, color=GREY, ls='--', lw=1)
    ax.axvline(0, color=GREY, ls='--', lw=1)
    ax.axvspan(z_logreg.min(), z_logreg.max(), color=BAD, alpha=0.15)
    ax.text((z_logreg.min() + z_logreg.max()) / 2 - 0.1, 0.90,
            'všechna skóre modelu\nna testovací sadě\nz ∈ ({}; {})'.format(
                czech(z_logreg.min(), 2), czech(z_logreg.max(), 2)),
            ha='right', fontsize=8.5, color=BAD)
    ax.plot([bias], [1 / (1 + np.exp(-bias))], 'o', color=BAD, ms=7)
    ax.annotate('průměrný vzorek: z = b = {}\nσ(b) = {}, což je podíl pitných v datech'.format(
        czech(bias, 4), czech(1 / (1 + np.exp(-bias)), 3)),
        xy=(bias, 1 / (1 + np.exp(-bias))), xytext=(-5.9, 0.60), fontsize=8.5, color=BAD,
        arrowprops=dict(arrowstyle='->', color=BAD, lw=1))
    ax.text(3.3, 0.53, 'práh 0,5', fontsize=8.5, color=GREY)
    ax.text(0.15, 0.02, 'z = 0', fontsize=8.5, color=GREY)
    ax.set_xlabel('skóre z = w₁x₁ + … + w₉x₉ + b')
    ax.set_ylabel('predikovaná pravděpodobnost p = σ(z)')
    ax.set_title('Sigmoida a to, kam na ní padly predikce logistické regrese',
                 fontsize=11, fontweight='bold')
    ax.grid(alpha=0.25)
    save(fig, '04-sigmoida.png')


def fig_rozsahy():
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.axvline(0.5, color=BAD, ls='--', lw=1.4)
    ax.text(0.505, 0.90, 'práh 0,5', color=BAD, fontsize=9)
    for i, (name, lo, hi, color) in enumerate([
        ('Logistická regrese', p_logreg.min(), p_logreg.max(), NEG),
        ('Náhodný les po tuningu', p_forest.min(), p_forest.max(), POS),
    ]):
        yy = 0.60 - i * 0.30
        ax.add_patch(Rectangle((lo, yy - 0.07), hi - lo, 0.14, color=color, alpha=0.75))
        ax.text(0.02, yy + 0.13, name, fontsize=9, color=EDGE)
        ax.text(lo - 0.008, yy, czech(lo, 2), ha='right', va='center', fontsize=8.5)
        ax.text(hi + 0.008, yy, czech(hi, 2), ha='left', va='center', fontsize=8.5)
    ax.set_xlabel('predikovaná pravděpodobnost pitnosti na testovací sadě')
    ax.set_title('Kam sahají predikce obou modelů', fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.25)
    save(fig, '05-rozsahy-predikci.png')


def fig_impurita():
    p = np.linspace(0.0001, 0.9999, 500)
    gini = 2 * p * (1 - p)
    ent = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(p, ent, color=EDGE, lw=2, label='entropie $I_H$ [bit]')
    ax.plot(p, gini, color=POS, lw=2, label='Gini $I_G$')
    for value, label, color, dx in [(0.3901, 'kořen\n2620 vzorků', BAD, -0.14),
                                    (0.7429, 'levý potomek\n70 vzorků', GOOD, 0.13),
                                    (0.3804, 'pravý potomek\n2550 vzorků', GOOD, 0.0)]:
        ax.plot([value], [2 * value * (1 - value)], 'o', color=color, ms=7, zorder=4)
        ax.annotate(label, xy=(value, 2 * value * (1 - value)),
                    xytext=(value + dx, 2 * value * (1 - value) - 0.22),
                    fontsize=8, color=color, ha='center',
                    arrowprops=dict(arrowstyle='->', color=color, lw=0.9))
    ax.text(0.5, 0.10,
            'kořen $I_G$ = 0,4758   →   vážený průměr potomků 0,4690   →   zisk 0,0068',
            fontsize=9, ha='center', color=BAD)
    ax.set_xlabel('podíl pitných vzorků v uzlu   p(1 | m)')
    ax.set_ylabel('nečistota uzlu')
    ax.set_title('Nečistota podle složení uzlu, s vyznačeným nejlepším dělením v datech',
                 fontsize=11, fontweight='bold')
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    save(fig, '06-impurita.png')


def fig_deleni():
    fig, ax = plt.subplots(figsize=(10, 5))
    blank(ax)
    box(ax, 0.33, 0.72, 0.34, 0.22,
        'kořen: 2620 vzorků\n1598 nepitných / 1022 pitných\np = 0,3901    $I_G$ = 0,4758', fs=9)
    ax.text(0.50, 0.665, 'Sulfate ≤ 258,97 ?', fontsize=9.5, ha='center',
            color=BAD, fontweight='bold')
    arrow(ax, 0.44, 0.715, 0.22, 0.53)
    arrow(ax, 0.56, 0.715, 0.78, 0.53)
    ax.text(0.29, 0.62, 'ano', fontsize=8.5, color=EDGE)
    ax.text(0.70, 0.62, 'ne', fontsize=8.5, color=EDGE)
    box(ax, 0.04, 0.30, 0.34, 0.22,
        'levý potomek: 70 vzorků\n74,3 % pitných\n$I_G$ = 0,3820', fs=9, fc='#e8f3ea')
    box(ax, 0.62, 0.30, 0.34, 0.22,
        'pravý potomek: 2550 vzorků\n38,0 % pitných\n$I_G$ = 0,4714', fs=9, fc='#f7e6e4')
    ax.text(0.21, 0.25, 'čistší, ale drobná kapsa', fontsize=8.5, ha='center', color=GOOD)
    ax.text(0.79, 0.25, 'poměr tříd skoro jako v kořeni', fontsize=8.5, ha='center', color=BAD)
    ax.text(0.50, 0.11,
            r'$IG = 0{,}4758 - \frac{70}{2620}\cdot 0{,}3820 - \frac{2550}{2620}\cdot 0{,}4714 = 0{,}0068$',
            fontsize=13, ha='center')
    ax.text(0.50, 0.01, 'nejlepší jediné pravidlo v datech ubere asi 1 % nečistoty',
            fontsize=8.5, ha='center', color=BAD)
    ax.set_title('Nejlepší možné dělení na trénovací sadě', fontsize=11, fontweight='bold')
    save(fig, '07-deleni-stromu.png')


def tree_glyph(ax, cx, cy, scale=1.0, color=EDGE):
    w, h = 0.05 * scale, 0.10 * scale
    ax.add_patch(Polygon([[cx, cy + h], [cx - w, cy - h], [cx + w, cy - h]],
                         closed=True, fc='#eef4ee', ec=color, lw=1.0, zorder=2))
    ax.plot([cx, cx - w * 0.55], [cy + h * 0.45, cy - h * 0.1], color=color, lw=0.7, zorder=3)
    ax.plot([cx, cx + w * 0.55], [cy + h * 0.45, cy - h * 0.1], color=color, lw=0.7, zorder=3)
    ax.plot([cx - w * 0.55, cx - w * 0.85], [cy - h * 0.1, cy - h * 0.8], color=color, lw=0.7, zorder=3)
    ax.plot([cx - w * 0.55, cx - w * 0.25], [cy - h * 0.1, cy - h * 0.8], color=color, lw=0.7, zorder=3)


def fig_les():
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    blank(ax)
    box(ax, 0.005, 0.35, 0.15, 0.18, 'trénovací sada\n2620 vzorků', fs=9)
    ys = [0.68, 0.47, 0.26, 0.05]
    labels = ['výběr 1', 'výběr 2', 'výběr 3', '…až výběr 400']
    for yy, label in zip(ys, labels):
        arrow(ax, 0.16, 0.44, 0.245, yy + 0.045, color=GREY, lw=0.9)
        box(ax, 0.25, yy, 0.155, 0.09, f'{label}\n2620 s vracením', fs=8)
        arrow(ax, 0.41, yy + 0.045, 0.455, yy + 0.045, color=GREY, lw=0.9)
        tree_glyph(ax, 0.515, yy + 0.045, scale=0.8)
        arrow(ax, 0.575, yy + 0.045, 0.655, 0.44, color=GREY, lw=0.9)
        ax.text(0.612, yy + 0.075, '$p_b(x)$', fontsize=8, color=EDGE)
    box(ax, 0.66, 0.35, 0.155, 0.18, 'průměr\npravděpodobností\nze 400 stromů', fs=8.5)
    arrow(ax, 0.82, 0.44, 0.855, 0.44)
    box(ax, 0.86, 0.36, 0.105, 0.16, 'práh\n0,5', fs=9, fc='#f6ece2')
    ax.text(0.327, 0.88, 'bootstrap: losování s vracením,\nkaždý strom vidí asi 63 % unikátních vzorků',
            fontsize=8.5, ha='center', color=BAD)
    ax.text(0.58, 0.88, 'v každém uzlu\njen 3 z 9 featur', fontsize=8.5, ha='center', color=BAD)
    ax.text(0.08, 0.14, 'stromy rostou hluboko\n(průměrně 21 pater, 155 listů)\na jednotlivě přeučují',
            fontsize=8.5, ha='center', color=GREY)
    ax.set_title('Náhodný les: 400 záměrně odlišných stromů a průměr jejich odpovědí',
                 fontsize=11, fontweight='bold')
    save(fig, '08-schema-lesa.png')


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(12, 4.8))
    blank(ax)
    ax.text(0.005, 0.94, 'Správně', fontsize=10.5, fontweight='bold', color=GOOD)
    box(ax, 0.02, 0.62, 0.12, 0.18, 'celá data\n3276', fs=8.5)
    arrow(ax, 0.145, 0.71, 0.185, 0.71)
    box(ax, 0.19, 0.62, 0.11, 0.18, 'split\n80 : 20', fs=8.5, fc='#f6ece2')
    arrow(ax, 0.305, 0.75, 0.355, 0.80)
    arrow(ax, 0.305, 0.67, 0.355, 0.62)
    box(ax, 0.36, 0.74, 0.25, 0.14, 'train 2620:   fit  →  transform', fs=8.5, fc='#e8f3ea')
    box(ax, 0.36, 0.55, 0.25, 0.14, 'test 656:   jen  transform', fs=8.5, fc='#e8f3ea')
    ax.text(0.625, 0.71, 'medián a (μ, σ) vznikly\njen z trénovací části',
            fontsize=8.5, color=GOOD, va='center')
    ax.text(0.845, 0.71, 'testovací skóre je\npoctivý odhad', fontsize=8.5, color=GOOD, va='center')

    ax.text(0.005, 0.42, 'Leakage', fontsize=10.5, fontweight='bold', color=BAD)
    box(ax, 0.02, 0.10, 0.12, 0.18, 'celá data\n3276', fs=8.5)
    arrow(ax, 0.145, 0.19, 0.185, 0.19, color=BAD)
    box(ax, 0.19, 0.10, 0.20, 0.18, 'imputace a škálování\nz celého datasetu', fs=8.5, fc='#f7e6e4')
    arrow(ax, 0.395, 0.19, 0.435, 0.19, color=BAD)
    box(ax, 0.44, 0.10, 0.11, 0.18, 'split\n80 : 20', fs=8.5, fc='#f7e6e4')
    ax.text(0.57, 0.19, 'medián zná i testovací\nvzorky', fontsize=8.5, color=BAD, va='center')
    ax.text(0.845, 0.19, 'testovací skóre je\nnadhodnocené', fontsize=8.5, color=BAD, va='center')
    ax.set_title('Kde by leakage vznikl a co mu brání', fontsize=11, fontweight='bold')
    save(fig, '09-pipeline-a-leakage.png')


def fig_kfold():
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    blank(ax)
    x0, w, gap = 0.13, 0.115, 0.008
    for row in range(5):
        yy = 0.78 - row * 0.145
        ax.text(0.115, yy + 0.045, f'fold {row + 1}', fontsize=9, ha='right', va='center')
        for col in range(5):
            xx = x0 + col * (w + gap)
            valid = col == row
            ax.add_patch(Rectangle((xx, yy), w, 0.09,
                                   fc='#f6d9c8' if valid else '#dfe8f1', ec=EDGE, lw=0.8))
            ax.text(xx + w / 2, yy + 0.045, 'validace\n524' if valid else 'trénink',
                    fontsize=7.5, ha='center', va='center')
        ax.text(0.755, yy + 0.045, 'pipeline se fituje znovu', fontsize=8, va='center', color=GREY)
    ax.text(0.13, 0.93, 'trénovací sada 2620 vzorků rozdělená na 5 dílů po 524',
            fontsize=9, color=EDGE)
    ax.text(0.13, 0.07, 'stratifikace: v každém dílu je 39 % pitných vzorků, stejně jako v celku',
            fontsize=8.5, color=BAD)
    ax.text(0.13, 0.015, 'výsledná hodnota metriky = průměr z pěti běhů', fontsize=8.5, color=EDGE)
    ax.set_title('Pětinásobná stratifikovaná cross-validace', fontsize=11, fontweight='bold')
    save(fig, '10-kfold.png')


def fig_matice():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax in axes:
        blank(ax)

    ax = axes[0]
    ax.text(0.5, 0.95, 'Orientace z materiálů', fontsize=10, ha='center', fontweight='bold')
    ax.text(0.5, 0.87, 'řádky = klasifikátor, sloupce = realita', fontsize=8.5,
            ha='center', color=GREY)
    for text, xx, yy, fc in [('TP', 0.30, 0.48, '#e8f3ea'), ('FP', 0.60, 0.48, '#f7e6e4'),
                             ('FN', 0.30, 0.20, '#f7e6e4'), ('TN', 0.60, 0.20, '#e8f3ea')]:
        box(ax, xx, yy, 0.28, 0.26, text, fs=13, fc=fc, weight='bold')
    ax.text(0.44, 0.78, 'realita\npozitivní', fontsize=8.5, ha='center')
    ax.text(0.74, 0.78, 'realita\nnegativní', fontsize=8.5, ha='center')
    ax.text(0.27, 0.61, 'model\nříká 1', fontsize=8.5, ha='right', va='center')
    ax.text(0.27, 0.33, 'model\nříká 0', fontsize=8.5, ha='right', va='center')
    ax.text(0.5, 0.08, 'P = TP + FN          N = TN + FP', fontsize=9, ha='center', color=EDGE)

    ax = axes[1]
    ax.text(0.5, 0.95, 'Orientace ve výstupu sklearn a v notebooku', fontsize=10,
            ha='center', fontweight='bold')
    ax.text(0.5, 0.87, 'řádky = realita, sloupce = predikce', fontsize=8.5, ha='center', color=GREY)
    for text, xx, yy, fc in [('TN = 295', 0.30, 0.48, '#e8f3ea'), ('FP = 105', 0.60, 0.48, '#f7e6e4'),
                             ('FN = 130', 0.30, 0.20, '#f7e6e4'), ('TP = 126', 0.60, 0.20, '#e8f3ea')]:
        box(ax, xx, yy, 0.28, 0.26, text, fs=11, fc=fc, weight='bold')
    ax.text(0.44, 0.78, 'predikce\nnepitná', fontsize=8.5, ha='center')
    ax.text(0.74, 0.78, 'predikce\npitná', fontsize=8.5, ha='center')
    ax.text(0.27, 0.61, 'nepitná\nN = 400', fontsize=8.5, ha='right', va='center')
    ax.text(0.27, 0.33, 'pitná\nP = 256', fontsize=8.5, ha='right', va='center')
    ax.text(0.5, 0.08, 'vyladěný náhodný les, testovací sada 656 vzorků',
            fontsize=8.5, ha='center', color=GREY)
    fig.suptitle('Táž matice záměn ve dvou orientacích', fontsize=11, fontweight='bold')
    fig.tight_layout()
    save(fig, '11-matice-zamen.png')


def fig_metriky():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    layout = [('TN = 295', 0.28, 0.50), ('FP = 105', 0.58, 0.50),
              ('FN = 130', 0.28, 0.22), ('TP = 126', 0.58, 0.22)]
    setups = [
        ('recall (TPR): jmenovatel je řádek', 'row',
         r'$TPR=\frac{TP}{TP+FN}=\frac{126}{256}=0{,}492$',
         'ze skutečně pitných model našel polovinu'),
        ('precision (PPV): jmenovatel je sloupec', 'col',
         r'$PPV=\frac{TP}{TP+FP}=\frac{126}{231}=0{,}545$',
         'z označených za pitné je pitná polovina'),
    ]
    for ax, (title, mode, formula, note) in zip(axes, setups):
        blank(ax)
        ax.text(0.5, 0.95, title, fontsize=10, ha='center', fontweight='bold')
        if mode == 'row':
            ax.add_patch(Rectangle((0.265, 0.205), 0.59, 0.27, fc='none', ec=BAD, lw=2.6, zorder=5))
        else:
            ax.add_patch(Rectangle((0.565, 0.205), 0.29, 0.55, fc='none', ec=BAD, lw=2.6, zorder=5))
        for text, xx, yy in layout:
            fc = '#e8f3ea' if 'TP' in text or 'TN' in text else '#f7e6e4'
            box(ax, xx, yy, 0.28, 0.26, text, fs=10.5, fc=fc, weight='bold')
        ax.text(0.42, 0.80, 'predikce 0', fontsize=8.5, ha='center')
        ax.text(0.72, 0.80, 'predikce 1', fontsize=8.5, ha='center')
        ax.text(0.25, 0.63, 'realita 0', fontsize=8.5, ha='right', va='center')
        ax.text(0.25, 0.35, 'realita 1', fontsize=8.5, ha='right', va='center')
        ax.text(0.5, 0.08, formula, fontsize=12, ha='center')
        ax.text(0.5, 0.005, note, fontsize=8.5, ha='center', color=GREY)
    fig.suptitle('Precision a recall se liší jen jmenovatelem', fontsize=11, fontweight='bold')
    fig.tight_layout()
    save(fig, '12-metriky-z-matice.png')


def fig_roc():
    fig, ax = plt.subplots(figsize=(6.4, 6))
    for probs, name, color in [(p_forest, 'Náhodný les po tuningu', POS),
                               (p_logreg, 'Logistická regrese', NEG)]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        ax.plot(fpr, tpr, color=color, lw=2,
                label='{} (AUC = {})'.format(name, czech(roc_auc_score(y_test, probs), 3)))
    ax.plot([0, 1], [0, 1], color=GREY, ls='--', lw=1, label='náhodné hádání (AUC = 0,500)')
    ax.set_xlabel('FPR = FP / N,  podíl falešných poplachů')
    ax.set_ylabel('TPR = TP / P,  podíl nalezených pitných')
    ax.set_title('ROC křivky na testovací sadě', fontsize=11, fontweight='bold')
    ax.legend(frameon=False, loc='lower right', fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.set_aspect('equal')
    save(fig, '13-roc.png')


def fig_search():
    rng = np.random.default_rng(RANDOM_STATE)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    grid = np.array([[a, b] for a in np.linspace(0.1, 0.9, 5) for b in np.linspace(0.1, 0.9, 5)])
    rand = rng.uniform(0.05, 0.95, size=(25, 2))
    for ax, points, title, note in [
        (axes[0], grid, 'Úplná mřížka', 'vyzkoušeno jen 5 různých hodnot\ndůležitého hyperparametru'),
        (axes[1], rand, 'Náhodné losování', 'vyzkoušeno 25 různých hodnot\ndůležitého hyperparametru'),
    ]:
        ax.scatter(points[:, 0], points[:, 1], s=28, color=EDGE, zorder=3)
        for value in points[:, 0]:
            ax.plot([value, value], [0.005, 0.05], color=BAD, lw=1.4, zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel('hyperparametr, na kterém záleží\n(červené čárky: vyzkoušené hodnoty)')
        ax.set_ylabel('hyperparametr, na kterém nezáleží')
        ax.set_title(title, fontsize=10.5, pad=34)
        ax.text(0.5, 1.02, note, fontsize=8.5, ha='center', va='bottom',
                color=BAD, transform=ax.transAxes)
    fig.suptitle('Proč stačí 30 náhodných kombinací místo mřížky o 1920 kombinacích',
                 fontsize=11, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, '14-grid-vs-random.png')


for figure in [fig_postup, fig_korelace, fig_prekryv, fig_schema_logreg, fig_sigmoida,
               fig_rozsahy, fig_impurita, fig_deleni, fig_les, fig_pipeline, fig_kfold,
               fig_matice, fig_metriky, fig_roc, fig_search]:
    figure()
