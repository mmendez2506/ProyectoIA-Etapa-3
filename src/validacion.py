"""Validación temporal del Paso 5.

Cuatro bloques de evaluación: 2023-S1, 2023-S2, 2024-S1, 2024-S2.
- Se entrena solo con filas cuyo desenlace ya terminó antes de empezar el bloque.
- Ningún vendedor de evaluación aparece en el entrenamiento de ese bloque.
- Las fotos de 2025 y 2026 quedan fuera y nunca se evalúan aquí.
"""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings('ignore')
GRUPOS = ['C', 'I', 'N', 'D', 'M', 'P', 'L', 'T']
NOMBRES = {'C': 'contexto', 'I': 'índice social', 'N': 'niveles', 'D': 'dinámica', 'M': 'dinero',
           'P': 'producto y horario', 'L': 'eliminaciones y operación', 'T': 'catch22'}
BLOQUES = [('2023-S1', '2023-01-01', '2023-07-01'), ('2023-S2', '2023-07-01', '2024-01-01'),
           ('2024-S1', '2024-01-01', '2024-07-01'), ('2024-S2', '2024-07-01', '2025-01-01')]
LIMITE_DESARROLLO = pd.Timestamp('2025-01-01')
LGB_BASE = dict(n_estimators=200, learning_rate=.03, num_leaves=7, min_child_samples=25, subsample=.8, subsample_freq=1,
                colsample_bytree=.6, reg_lambda=5, verbose=-1, n_jobs=1)


def cargar(ruta):
    d = pd.read_parquet(ruta)
    assert 't0' in d.columns
    return d


def desarrollo(d):
    """Lo único que este paso puede mirar."""
    return d[d['t0'] < LIMITE_DESARROLLO].reset_index(drop=True)


def columnas(d, grupos):
    prefijos = tuple(g + '_' for g in grupos)
    return [c for c in d.columns if c.startswith(prefijos)]


def particiones(d):
    for nombre, a, b in BLOQUES:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        te = d[(d['t0'] >= a) & (d['t0'] < b)]
        tr = d[(d['fin_h'] < a) & ~d['user_id'].isin(te['user_id'])]
        assert te['t0'].max() < LIMITE_DESARROLLO
        assert not set(tr['user_id']) & set(te['user_id'])
        assert tr['fin_h'].max() < a
        yield nombre, tr, te


def modelo(tipo='lgb', semilla=0, params=None):
    if tipo == 'lgb':
        return lgb.LGBMClassifier(**{**LGB_BASE, **(params or {})}, random_state=semilla)
    if tipo == 'logistica':
        return make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                             QuantileTransformer(n_quantiles=200, output_distribution='normal', random_state=semilla),
                             LogisticRegression(C=(params or {}).get('C', .05), max_iter=1000, class_weight='balanced'))
    raise ValueError(tipo)


def puntuar(tr, te, cols, tipo='lgb', semillas=(0,), params=None, objetivo='y', pesos=None):
    cols = [c for c in cols if tr[c].notna().any() and tr[c].nunique(dropna=True) > 1]
    if not cols:
        return np.full(len(te), .5)
    p = np.zeros(len(te))
    for s in semillas:
        m = modelo(tipo, s, params)
        if tipo == 'lgb' and pesos is not None:
            m.fit(tr[cols], tr[objetivo], sample_weight=pesos(tr))
        else:
            m.fit(tr[cols], tr[objetivo])
        p += m.predict_proba(te[cols])[:, 1]
    return p / len(semillas)


def ks(y, p):
    # KS = max|TPR - FPR| (misma definición que antes) sobre los umbrales distintos del puntaje; roc_curve agrupa los empates,
    # de modo que un puntaje constante da 0.
    y = np.asarray(y)
    if y.min() == y.max():
        return float('nan')
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.abs(tpr - fpr).max())


def senalar_top(p, pct=.2, semilla=0):
    """Máscara booleana con las observaciones señaladas como el `pct` más riesgoso.

    Es la única regla del proyecto para "el 20 % de mayor puntaje": señala exactamente
    k = max(1, round(n · pct)) observaciones, las de mayor puntaje. Si hay empates en el corte,
    se desempata al azar con una semilla fija; el resultado es reproducible con el mismo orden de
    filas (el azar se asigna por posición, así que reordenar filas empatadas en el corte puede cambiar cuáles
    quedan). Un puntaje faltante (NaN) cuenta como el más bajo.
    No usar `p >= quantile(p, 1 - pct)`: con empates señala más de k.
    """
    p = np.asarray(p, dtype=float)
    n = len(p)
    senal = np.zeros(n, dtype=bool)
    if n == 0:
        return senal
    k = min(n, max(1, round(n * pct)))
    desempate = np.random.default_rng(semilla).random(n)
    orden = np.lexsort((desempate, -p))   # primero el puntaje de mayor a menor; el azar solo rompe empates
    senal[orden[:k]] = True
    return senal


def test_senalar_top():
    """Comprueba que senalar_top señala exactamente k aun con empates en el corte."""
    for p in (np.ones(50), np.repeat([.9, .5, .1], [7, 30, 13]), np.r_[np.full(10, .8), np.linspace(0, .5, 40)],
              np.array([.3, np.nan, .3, .9, np.nan])):
        for pct in (.05, .2, .3, 1.0):
            s = senalar_top(p, pct)
            k = min(len(p), max(1, round(len(p) * pct)))
            assert s.sum() == k, f'senalar_top señaló {s.sum()} en lugar de {k}'
            assert np.array_equal(s, senalar_top(p, pct)), 'senalar_top no es reproducible'
            fuera = np.nan_to_num(p[~s], nan=-np.inf)
            assert not len(fuera) or np.nan_to_num(p[s], nan=-np.inf).min() >= fuera.max(), 'quedó fuera un puntaje mayor'
    assert senalar_top(np.array([])).sum() == 0


def recall_top(y, p, pct=.2):
    """Recall y precisión al señalar el `pct` de mayor puntaje (con senalar_top)."""
    y = np.asarray(y)
    s = senalar_top(p, pct)
    return y[s].sum() / max(y.sum(), 1), y[s].mean()


def evaluar(d, cols, tipo='lgb', semillas=(0,), params=None, objetivo='y', pesos=None):
    """Devuelve métricas y las notas fuera de muestra."""
    aucs, oof = {}, []
    for nombre, tr, te in particiones(d):
        p = puntuar(tr, te, cols, tipo, semillas, params, objetivo, pesos)
        aucs[nombre] = roc_auc_score(te[objetivo], p)
        x = te[['user_id', 't', 't0', objetivo]].copy()
        x['score'], x['bloque'] = p, nombre
        oof.append(x)
    oof = pd.concat(oof, ignore_index=True)
    r, prec = [], []
    prs, kss = [], []
    for _, g in oof.groupby('bloque'):
        a, b = recall_top(g[objetivo].values, g['score'].values)
        r.append(a); prec.append(b)
        prs.append(average_precision_score(g[objetivo], g['score']))
        kss.append(ks(g[objetivo].values, g['score'].values))
    met = dict(auc=np.mean(list(aucs.values())), auc_min=min(aucs.values()), auc_max=max(aucs.values()), pr_auc=np.mean(prs), ks=np.mean(kss),
               recall_20=np.mean(r), precision_20=np.mean(prec), prevalencia=oof[objetivo].mean(), **{f'auc_{k}': v for k, v in aucs.items()})
    return met, oof


def auc_por_bloque(oof, col='score', objetivo='y'):
    return np.mean([roc_auc_score(g[objetivo], g[col]) for _, g in oof.groupby('bloque')])


def boot_auc(oof, n=1000, semilla=1, objetivo='y'):
    """Intervalo del AUC medio por bloque, remuestreando vendedores."""
    rng = np.random.default_rng(semilla)
    idx = oof.groupby('user_id').indices
    us = np.array(list(idx))
    vals = []
    for _ in range(n):
        s = np.concatenate([idx[u] for u in rng.choice(us, len(us))])
        g = oof.iloc[s]
        try:
            vals.append(auc_por_bloque(g, objetivo=objetivo))
        except ValueError:
            pass
    return np.percentile(vals, [2.5, 97.5])


def boot_dif(oof_a, oof_b, n=1000, semilla=2, objetivo='y'):
    """Intervalo pareado de AUC(b) - AUC(a), con los mismos vendedores."""
    a = oof_a.merge(oof_b[['user_id', 't', 't0', 'score']], on=['user_id', 't', 't0'], suffixes=('_a', '_b'))
    rng = np.random.default_rng(semilla)
    idx = a.groupby('user_id').indices
    us = np.array(list(idx))
    vals = []
    for _ in range(n):
        s = np.concatenate([idx[u] for u in rng.choice(us, len(us))])
        g = a.iloc[s]
        try:
            vals.append(auc_por_bloque(g, 'score_b', objetivo) - auc_por_bloque(g, 'score_a', objetivo))
        except ValueError:
            pass
    base = auc_por_bloque(a, 'score_b', objetivo) - auc_por_bloque(a, 'score_a', objetivo)
    return base, *np.percentile(vals, [2.5, 97.5])
