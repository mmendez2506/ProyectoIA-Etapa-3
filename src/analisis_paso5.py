"""Análisis del Paso 5 sobre los resultados del tamizaje. Nunca evalúa 2025-2026."""
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

import construir_paneles as cp
from validacion import (GRUPOS, boot_auc, boot_dif, cargar, columnas, desarrollo, evaluar, particiones, puntuar, recall_top,
                        senalar_top)
from variables import cargar_series, tabla_ids

warnings.filterwarnings('ignore')
SAL = Path('resultados/paso5')
RUTAS = {'principal': 'datos/intermedios/variables_principal_W4.parquet', 'nuevos': 'datos/intermedios/variables_nuevos_K14.parquet'}
SEM = (0, 1, 2, 3, 4)
salida = {}


def aporte_por_grupo(t):
    filas = []
    t = t.copy()
    t['set'] = t['grupos'].map(lambda s: frozenset(s.split('+')))
    for mod, g in t.groupby('modelo'):
        val = dict(zip(g['set'], g['auc']))
        for gr in GRUPOS:
            difs = [v - val[s - {gr}] for s, v in val.items() if gr in s and len(s) > 1]
            solo = val[frozenset([gr])]
            sin = val[frozenset(GRUPOS) - {gr}]
            filas.append(dict(modelo=mod, grupo=gr, solo=round(solo, 3), aporte_medio=round(np.mean(difs), 4), aporte_mediana=round(np.median(difs), 4),
                              pct_combos_mejora=round(100 * np.mean(np.array(difs) > 0), 1), quitarlo_del_total=round(val[frozenset(GRUPOS)] - sin, 4)))
    return pd.DataFrame(filas)


def controles_negativos(d, cols):
    """Si un modelo sin información real da más de ~0.5, la validación está mal."""
    rng = np.random.default_rng(5)
    aucs = []
    for k in range(5):
        x = d.copy()
        x['y'] = rng.permutation(x['y'].values)
        aucs.append(evaluar(x, cols, 'lgb')[0]['auc'])
    ruido = d.copy()
    ruido_cols = []
    for k in range(10):
        ruido[f'R_{k}'] = rng.normal(size=len(ruido))
        ruido_cols.append(f'R_{k}')
    r = evaluar(ruido, ruido_cols, 'lgb')[0]['auc']
    return dict(etiquetas_barajadas_media=round(float(np.mean(aucs)), 3), etiquetas_barajadas_rango=[round(min(aucs), 3), round(max(aucs), 3)], solo_ruido=round(r, 3))


def otros_modelos(d, cols):
    filas = []
    rng = np.random.default_rng(7)

    def fila(nombre, oof):
        a = np.mean([roc_auc_score(g['y'], g['score']) for _, g in oof.groupby('bloque')])
        return dict(modelo=nombre, auc=round(a, 4))

    def correr(fab, nombre):
        oof = []
        for bl, tr, te in particiones(d):
            cs = [c for c in cols if tr[c].notna().any() and tr[c].nunique(dropna=True) > 1]
            m = fab()
            m.fit(tr[cs], tr['y'])
            x = te[['user_id', 't', 't0', 'y']].copy()
            x['score'] = m.predict_proba(te[cs])[:, 1]
            x['bloque'] = bl
            oof.append(x)
        return fila(nombre, pd.concat(oof))

    filas.append(correr(lambda: make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=400, min_samples_leaf=10, max_features='sqrt', n_jobs=12, random_state=0, class_weight='balanced_subsample')), 'random forest'))
    filas.append(correr(lambda: xgb.XGBClassifier(n_estimators=200, learning_rate=.03, max_depth=3, subsample=.8, colsample_bytree=.6, reg_lambda=5, n_jobs=12, random_state=0, eval_metric='logloss'), 'xgboost'))
    for C in (.005, .01, .05, .2, 1):
        filas.append(dict(modelo=f'logística C={C}', auc=round(evaluar(d, cols, 'logistica', params={'C': C})[0]['auc'], 4)))

    espacio = [dict(n_estimators=int(rng.choice([100, 200, 400, 800])), learning_rate=float(rng.choice([.01, .02, .03, .05])), num_leaves=int(rng.choice([3, 5, 7, 15])),
                    min_child_samples=int(rng.choice([10, 25, 50, 100])), colsample_bytree=float(rng.choice([.3, .5, .7])), reg_lambda=float(rng.choice([1, 5, 20])),
                    subsample=.8, subsample_freq=1) for _ in range(40)]
    res = Parallel(n_jobs=14)(delayed(lambda p: {**p, 'auc': evaluar(d, cols, 'lgb', params=p)[0]['auc']})(p) for p in espacio)
    busq = pd.DataFrame(res).sort_values('auc', ascending=False)
    mejor = {k: v for k, v in busq.iloc[0].to_dict().items() if k != 'auc'}
    mejor = {k: (int(v) if k in ('n_estimators', 'num_leaves', 'min_child_samples', 'subsample_freq') else float(v)) for k, v in mejor.items()}
    return pd.DataFrame(filas), busq, mejor


def importancia(d, cols, n=20):
    por_bloque = []
    for bl, tr, te in particiones(d):
        cs = [c for c in cols if tr[c].notna().any() and tr[c].nunique(dropna=True) > 1]
        vals = np.zeros(len(cs))
        for s in SEM:
            m = lgb.LGBMClassifier(n_estimators=200, learning_rate=.03, num_leaves=7, min_child_samples=25, subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=5, verbose=-1, n_jobs=8, random_state=s).fit(tr[cs], tr['y'])
            sv = shap.TreeExplainer(m).shap_values(te[cs])
            sv = sv[1] if isinstance(sv, list) else sv
            vals += np.abs(sv).mean(axis=0)
            if s == 0:
                signo = {c: np.corrcoef(te[c].fillna(te[c].median()), sv[:, j])[0, 1] if te[c].nunique() > 1 else np.nan for j, c in enumerate(cs)}
        por_bloque.append(pd.Series(vals / len(SEM), cs, name=bl))
        if bl == '2024-S2':
            signos = signo
    t = pd.concat(por_bloque, axis=1)
    t['media'] = t.mean(axis=1)
    rangos = t[[c for c in t.columns if c != 'media']].rank(ascending=False)
    pares = [spearmanr(rangos.iloc[:, i], rangos.iloc[:, j], nan_policy='omit').correlation for i in range(rangos.shape[1]) for j in range(i + 1, rangos.shape[1])]
    top = t.sort_values('media', ascending=False).head(n)
    top = top.assign(signo=[round(signos.get(c, np.nan), 2) for c in top.index]).round(4)
    tops = [set(t[c].dropna().sort_values(ascending=False).head(15).index) for c in t.columns if c != 'media']
    jac = [len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1:]]
    return top, dict(spearman_rangos=round(float(np.mean(pares)), 3), jaccard_top15=round(float(np.mean(jac)), 3))


def dinero(estudio, d, oof, tramos, series, ruta_extra=None):
    deuda_final = pd.read_parquet('datos/intermedios/base/libro_deudas.parquet').sort_values(['user_id', 'date', 'id']).groupby('user_id')['saldo_nuevo'].last()
    x = oof.merge(d[['user_id', 't', 't0', 'r_i', 'N_log_venta']], on=['user_id', 't', 't0'])
    fin = tramos.set_index(['user_id', 't'])['fin']
    D, U = [], []
    for f in x.itertuples():
        fechas, s = series[f.user_id]
        i = int(np.searchsorted(fechas.values, np.datetime64(f.t0)))
        j = int(np.searchsorted(fechas.values, np.datetime64(fin[(f.user_id, f.t)]))) + 1
        U.append(s['utilidad'][i:j].sum())
        deuda = max(deuda_final.get(f.user_id, 0), 0) if pd.notna(f.r_i) else 0
        D.append(max(deuda - max(s['saldo'][i - 1] if i else 0, 0), 0))
    x['D'], x['U'] = D, U
    filas = []
    for pct in (.05, .10, .20, .30):
        for col, nom in (('score', 'modelo'), ('score_pond', 'modelo ponderado por deuda'), ('N_log_venta', 'regla: más venta')):
            if col not in x:
                continue
            sel = pd.concat([g[senalar_top(g[col].values, pct)] for _, g in x.groupby('bloque')])
            # Un vendedor cuenta una vez: su primera señal
            sel = sel.sort_values('t0').drop_duplicates(['user_id', 't'])
            total = x.sort_values('t0').drop_duplicates(['user_id', 't'])['D'].sum()
            filas.append(dict(estudio=estudio, grupo_pct=int(pct * 100), forma=nom, vendedores=len(sel), caen_pct=round(100 * sel['y'].mean(), 1),
                              deuda_pct=round(100 * sel['D'].sum() / total, 1), deuda=round(sel['D'].sum()), ganancia=round(sel['U'].sum()),
                              razon=round(sel['D'].sum() / sel['U'].sum(), 3) if sel['U'].sum() > 0 else np.nan, neto_si_corta=round(sel['D'].sum() - sel['U'].sum())))
    return pd.DataFrame(filas)


ini = time.time()
series = cargar_series()
cp.FIN = max(f[-1] for f, _ in series.values())
ids = tabla_ids()
tr_base = cp.tramos_base()
tr_base = tr_base[tr_base['user_id'].isin(series)]

for estudio, ruta in RUTAS.items():
    d = desarrollo(cargar(ruta))
    t = pd.read_csv(SAL / f'tamizaje_{estudio}.csv')
    res = {}
    aporte_por_grupo(t).to_csv(SAL / f'aporte_grupos_{estudio}.csv', index=False)
    mejor_fila = t.iloc[0]
    print(f'== {estudio}: mejor {mejor_fila.modelo} {mejor_fila.grupos} AUC {mejor_fila.auc:.3f}', flush=True)

    # Regla de una desviación: el conjunto más simple que no se distingue del mejor
    mejor_cols = columnas(d, mejor_fila.grupos.split('+'))
    _, oof_mejor = evaluar(d, mejor_cols, mejor_fila.modelo, SEM)
    lo, hi = boot_auc(oof_mejor)
    res['mejor'] = dict(grupos=mejor_fila.grupos, modelo=mejor_fila.modelo, auc_5sem=round(np.mean([roc_auc_score(g['y'], g['score']) for _, g in oof_mejor.groupby('bloque')]), 4), ic95=[round(lo, 3), round(hi, 3)])
    ee = (hi - lo) / (2 * 1.96)
    candidatos = t[(t['auc'] >= mejor_fila.auc - ee)].sort_values(['n_variables', 'auc'], ascending=[True, False])
    simple = candidatos.iloc[0]
    res['simple'] = dict(grupos=simple.grupos, modelo=simple.modelo, auc=round(simple.auc, 4), n_variables=int(simple.n_variables), error_estandar=round(ee, 4))
    print(json.dumps(res, ensure_ascii=False), flush=True)

    # Contraste de la hipótesis de la Etapa 1, con el mismo modelo
    comparaciones = {'solo contexto e índice': ['C', 'I'], 'estática (contexto, índice, niveles)': ['C', 'I', 'N'], '+ dinámica': ['C', 'I', 'N', 'D'],
                     '+ dinámica y dinero': ['C', 'I', 'N', 'D', 'M'], 'estática + dinero sin dinámica': ['C', 'I', 'N', 'M'],
                     '+ producto y operación': ['C', 'I', 'N', 'D', 'M', 'P', 'L'], 'todo': GRUPOS, 'mejor del tamizaje': mejor_fila.grupos.split('+'), 'más simple equivalente': simple.grupos.split('+')}
    filas, oofs = [], {}
    for nombre, gr in comparaciones.items():
        for mod in ('lgb', 'logistica'):
            m, oof = evaluar(d, columnas(d, gr), mod, SEM if mod == 'lgb' else (0,))
            oofs[(nombre, mod)] = oof
            filas.append(dict(conjunto=nombre, modelo=mod, n_variables=len(columnas(d, gr)), **{k: round(v, 4) for k, v in m.items()}))
    pd.DataFrame(filas).to_csv(SAL / f'comparacion_{estudio}.csv', index=False)
    base_key = ('estática (contexto, índice, niveles)', 'lgb')
    difs = []
    for nombre in comparaciones:
        if (nombre, 'lgb') != base_key:
            b, l, h = boot_dif(oofs[base_key], oofs[(nombre, 'lgb')])
            difs.append(dict(contra='estática', conjunto=nombre, dif=round(b, 4), ic_bajo=round(l, 4), ic_alto=round(h, 4)))
    b, l, h = boot_dif(oofs[('todo', 'logistica')], oofs[('todo', 'lgb')])
    difs.append(dict(contra='logística (todo)', conjunto='lgb (todo)', dif=round(b, 4), ic_bajo=round(l, 4), ic_alto=round(h, 4)))
    b, l, h = boot_dif(oofs[('estática (contexto, índice, niveles)', 'logistica')], oofs[('+ dinámica', 'logistica')])
    difs.append(dict(contra='estática logística', conjunto='+ dinámica logística', dif=round(b, 4), ic_bajo=round(l, 4), ic_alto=round(h, 4)))
    pd.DataFrame(difs).to_csv(SAL / f'hipotesis_{estudio}.csv', index=False)
    print(pd.DataFrame(difs).to_string(index=False), flush=True)

    # Conjunto de trabajo: el más simple equivalente
    cols = columnas(d, simple.grupos.split('+'))
    res['control_negativo'] = controles_negativos(d, cols)
    print(res['control_negativo'], flush=True)
    otros, busq, mejor_params = otros_modelos(d, cols)
    otros.to_csv(SAL / f'otros_modelos_{estudio}.csv', index=False)
    busq.to_csv(SAL / f'busqueda_lgb_{estudio}.csv', index=False)
    res['busqueda'] = dict(mejor_auc=round(busq['auc'].max(), 4), mediana_auc=round(busq['auc'].median(), 4), peor_auc=round(busq['auc'].min(), 4), params=mejor_params)
    print(otros.to_string(index=False), res['busqueda'], flush=True)

    top, estab = importancia(d, cols)
    top.to_csv(SAL / f'importancia_{estudio}.csv')
    res['estabilidad'] = estab
    print(top[['media', 'signo']].head(15).to_string(), estab, flush=True)

    # Dinero
    _, oof = evaluar(d, cols, simple.modelo, SEM)
    oof_pond = []
    for bl, tr, te in particiones(d):
        pond = lambda f: 1 + np.where(f['y'] == 1, np.expm1(f['N_log_venta'].fillna(0)) / (np.expm1(f['N_log_venta'].fillna(0)).median() + 1), 0)
        p = puntuar(tr, te, cols, 'lgb', SEM, pesos=pond)
        z = te[['user_id', 't', 't0']].copy()
        z['score_pond'] = p
        oof_pond.append(z)
    oof = oof.merge(pd.concat(oof_pond), on=['user_id', 't', 't0'])
    dinero(estudio, d, oof, tr_base, series).to_csv(SAL / f'dinero_{estudio}.csv', index=False)
    oof.to_parquet(SAL / f'oof_{estudio}.parquet', index=False)

    salida[estudio] = res
    json.dump(salida, open(SAL / 'resumen.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'-- {estudio} listo, {time.time() - ini:.0f}s', flush=True)

# Sensibilidad de la ventana con los mismos grupos
filas = []
for estudio, rutas, gr in (('principal', {f'W={w}': f'datos/intermedios/variables_principal_W{w}.parquet' for w in (4, 8, 12)}, salida['principal']['simple']['grupos'].split('+')),
                           ('nuevos', {f'K={k}': f'datos/intermedios/variables_nuevos_K{k}.parquet' for k in (7, 14, 21)}, salida['nuevos']['simple']['grupos'].split('+'))):
    mod = salida[estudio]['simple']['modelo']
    for nom, r in rutas.items():
        d = desarrollo(cargar(r))
        m, oof = evaluar(d, columnas(d, gr), mod, SEM)
        lo, hi = boot_auc(oof, 500)
        filas.append(dict(estudio=estudio, ventana=nom, filas=len(d), positivos=int(d.y.sum()), vendedores_pos=d[d.y == 1][['user_id', 't']].drop_duplicates().shape[0], auc=round(m['auc'], 4), ic_bajo=round(lo, 3), ic_alto=round(hi, 3), recall_20=round(m['recall_20'], 3), precision_20=round(m['precision_20'], 3), prevalencia=round(m['prevalencia'], 3)))
        if estudio == 'nuevos':
            d2 = d.assign(y=d['y_abandono'])
            m2, _ = evaluar(d2, columnas(d2, gr), mod, SEM)
            filas.append(dict(estudio='nuevos, etiqueta abandono', ventana=nom, filas=len(d2), positivos=int(d2.y.sum()), auc=round(m2['auc'], 4), recall_20=round(m2['recall_20'], 3), precision_20=round(m2['precision_20'], 3), prevalencia=round(m2['prevalencia'], 3)))
pd.DataFrame(filas).to_csv(SAL / 'sensibilidad_ventana.csv', index=False)

# Sensibilidad de B y H en el estudio principal
filas = []
gr = salida['principal']['simple']['grupos'].split('+')
mod = salida['principal']['simple']['modelo']
for B, H in [(6, 16), (4, 16), (7, 16), (9, 16), (2, 16), (0, 16), (6, 8), (6, 12)]:
    p = cp.panel_principal(tr_base, series, 4, B=B, H=H)
    v = cp.agregar_variables(p, series, ids, 28)
    d = desarrollo(v)
    m, _ = evaluar(d, columnas(d, gr), mod, SEM)
    filas.append(dict(B=B, H=H, filas=len(d), positivos=int(d.y.sum()), vendedores_pos=d[d.y == 1][['user_id', 't']].drop_duplicates().shape[0], auc=round(m['auc'], 4), recall_20=round(m['recall_20'], 3), precision_20=round(m['precision_20'], 3), prevalencia=round(m['prevalencia'], 3)))
    print(filas[-1], flush=True)
pd.DataFrame(filas).to_csv(SAL / 'sensibilidad_BH.csv', index=False)
print('LISTO', time.time() - ini, flush=True)
