"""Paso 6: comparación de modelos y contraste de la hipótesis con la división de la Etapa 1.

Mismos cuatro bloques de 2023-2024 que el Paso 5. Nunca evalúa 2025-2026.
Correr desde la raíz: PYTHONPATH=src .venv/Scripts/python.exe src/comparar_modelos.py
"""
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from scipy.stats import rankdata

from division_dinamica import dividir, tipo
from modelos import PLTR, aleatorio, mayoria
from validacion import LGB_BASE, boot_auc, boot_dif, cargar, columnas, desarrollo, ks, modelo, particiones, recall_top

warnings.filterwarnings('ignore')
SAL = Path('resultados/paso6')
SAL.mkdir(parents=True, exist_ok=True)
P5 = json.load(open('resultados/paso5/resumen.json', encoding='utf-8'))
RUTAS = {'principal': 'datos/intermedios/variables_principal_W4.parquet', 'nuevos': 'datos/intermedios/variables_nuevos_K14.parquet'}
SEM = (0, 1, 2, 3, 4)


def fabricas(estudio):
    ajust = P5[estudio]['busqueda']['params']
    return {
        'mayoría (trivial)': lambda s: mayoria(),
        'aleatorio estratificado (trivial)': lambda s: aleatorio(s),
        'logística regularizada': lambda s: modelo('logistica', s),
        'PLTR': lambda s: PLTR(semilla=s),
        'random forest': lambda s: make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(
            n_estimators=500, min_samples_leaf=10, max_features='sqrt', class_weight='balanced_subsample', n_jobs=4, random_state=s)),
        'xgboost': lambda s: xgb.XGBClassifier(n_estimators=200, learning_rate=.03, max_depth=3, subsample=.8, colsample_bytree=.6,
                                               reg_lambda=5, n_jobs=4, random_state=s, eval_metric='logloss'),
        'lightgbm': lambda s: modelo('lgb', s),
        'lightgbm ajustado en Paso 5': lambda s: lgb.LGBMClassifier(**{**LGB_BASE, **ajust}, random_state=s),
    }


DETERMINISTAS = {'mayoría (trivial)', 'logística regularizada'}


def oof_de(d, cols, fab, nombre):
    semillas = (0,) if nombre in DETERMINISTAS else SEM
    partes = []
    for bl, tr, te in particiones(d):
        cs = [c for c in cols if tr[c].notna().any() and tr[c].nunique(dropna=True) > 1]
        p = np.zeros(len(te))
        for s in semillas:
            m = fab(s).fit(tr[cs], tr['y'])
            p += m.predict_proba(te[cs])[:, 1]
        x = te[['user_id', 't', 't0', 'y']].copy()
        x['score'], x['bloque'] = p / len(semillas), bl
        partes.append(x)
    return pd.concat(partes, ignore_index=True)


def metricas(oof):
    filas = []
    for _, g in oof.groupby('bloque'):
        a = roc_auc_score(g['y'], g['score']) if g['score'].nunique() > 1 else .5
        r, p = recall_top(g['y'].values, g['score'].values)
        filas.append(dict(auc=a, ks=ks(g['y'].values, g['score'].values), recall_20=r, precision_20=p))
    m = pd.DataFrame(filas)
    return dict(auc=m['auc'].mean(), auc_min=m['auc'].min(), auc_max=m['auc'].max(), ks=m['ks'].mean(),
                recall_20=m['recall_20'].mean(), precision_20=m['precision_20'].mean())


def promedio_rangos(a, b):
    x = a.copy()
    x['score'] = 0.0
    for bl in x['bloque'].unique():
        k = x['bloque'] == bl
        x.loc[k, 'score'] = (rankdata(a.loc[k, 'score']) + rankdata(b.loc[k, 'score'])) / (2 * k.sum())
    return x


if __name__ == '__main__':
    ini = time.time()
    resumen = {}
    for estudio, ruta in RUTAS.items():
        d = desarrollo(cargar(ruta))
        todas = columnas(d, ['C', 'I', 'N', 'D', 'M', 'P', 'L', 'T'])
        est, din = dividir(todas)
        conjuntos = {'estática (regla Etapa 1)': est, 'estática + dinámica': todas,
                     'simple del Paso 5': columnas(d, P5[estudio]['simple']['grupos'].split('+')),
                     'mejor del Paso 5': columnas(d, P5[estudio]['mejor']['grupos'].split('+'))}
        print(f'== {estudio}: {len(est)} estáticas, {len(din)} dinámicas', flush=True)

        # 1. Todos los modelos sobre cada conjunto
        fab = fabricas(estudio)
        tareas = [(cn, mn) for cn in conjuntos for mn in fab]
        oofs = dict(zip(tareas, Parallel(n_jobs=6)(delayed(oof_de)(d, conjuntos[cn], fab[mn], mn) for cn, mn in tareas)))
        for cn in conjuntos:
            oofs[(cn, 'promedio logística + lightgbm')] = promedio_rangos(oofs[(cn, 'logística regularizada')], oofs[(cn, 'lightgbm')])
        filas = []
        for (cn, mn), oof in oofs.items():
            filas.append(dict(conjunto=cn, modelo=mn, n_variables=len(conjuntos[cn]), **{k: round(v, 4) for k, v in metricas(oof).items()}))
        tabla = pd.DataFrame(filas).sort_values('auc', ascending=False)
        tabla.to_csv(SAL / f'modelos_{estudio}.csv', index=False)
        print(tabla.head(12).to_string(index=False), flush=True)

        # 2. Cada modelo contra la logística sobre el mismo conjunto (la Etapa 1 exige superarla)
        difs = []
        for cn in conjuntos:
            base = oofs[(cn, 'logística regularizada')]
            for mn in list(fab) + ['promedio logística + lightgbm']:
                if mn == 'logística regularizada':
                    continue
                b, lo, hi = boot_dif(base, oofs[(cn, mn)], 1000)
                difs.append(dict(conjunto=cn, modelo=mn, dif_vs_logistica=round(b, 4), ic_bajo=round(lo, 4), ic_alto=round(hi, 4)))
        pd.DataFrame(difs).to_csv(SAL / f'contra_logistica_{estudio}.csv', index=False)

        # 3. Hipótesis: estática contra estática + cada tipo de dinámica, mismo modelo
        hip = []
        for mn in ('logística regularizada', 'lightgbm', 'PLTR'):
            base = oofs[('estática (regla Etapa 1)', mn)]
            variantes = {'+ toda la dinámica': todas}
            for t in ('tendencia', 'variabilidad', 'recencia', 'cambio'):
                variantes[f'+ {t}'] = est + [c for c in din if tipo(c) == t]
            for vn, cols in variantes.items():
                oof = oofs[('estática + dinámica', mn)] if vn == '+ toda la dinámica' else oof_de(d, cols, fab[mn], mn)
                b, lo, hi = boot_dif(base, oof, 1000)
                hip.append(dict(modelo=mn, variante=vn, n_dinamicas=len(cols) - len(est), auc_estatica=round(metricas(base)['auc'], 4),
                                auc_con=round(metricas(oof)['auc'], 4), dif=round(b, 4), ic_bajo=round(lo, 4), ic_alto=round(hi, 4),
                                respaldada=bool(lo > 0)))
        hip = pd.DataFrame(hip)
        hip.to_csv(SAL / f'hipotesis_{estudio}.csv', index=False)
        print(hip.to_string(index=False), flush=True)

        # 4. Intervalo del mejor y reglas que usó PLTR
        mejor = tabla[~tabla['modelo'].str.contains('trivial')].iloc[0]
        lo, hi = boot_auc(oofs[(mejor['conjunto'], mejor['modelo'])], 1000)
        pl = PLTR().fit(d[conjuntos['simple del Paso 5']].values, d['y'].values)
        resumen[estudio] = dict(estaticas=len(est), dinamicas=len(din), mejor=dict(conjunto=mejor['conjunto'], modelo=mejor['modelo'], auc=mejor['auc'], ic95=[round(lo, 3), round(hi, 3)]),
                                pltr_reglas_usadas=pl.n_reglas_usadas_)
        json.dump(resumen, open(SAL / 'resumen.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(resumen[estudio], f'{time.time() - ini:.0f}s', flush=True)
    print('LISTO', flush=True)
