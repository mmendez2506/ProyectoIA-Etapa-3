"""Paso 7: prueba final con las fotos de 2025-2026. Se corre UNA sola vez.

Lee resultados/prueba_final/plan_congelado.json, que debe estar en un commit de git
antes de correr: así queda constancia de que la elección se hizo sin ver 2025-2026.

Entrena con todo lo que terminó antes de 2025 (sin los vendedores de la prueba) y
evalúa en las fotos de 2025-2026 con desenlace completo.
"""
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from comparar_modelos import fabricas
from division_dinamica import dividir
from modelos_extra import FAB
from validacion import LIMITE_DESARROLLO, cargar, columnas, ks, recall_top
from variables import cargar_series

warnings.filterwarnings('ignore')
SAL = Path('resultados/prueba_final')
LIMITE = LIMITE_DESARROLLO   # el ensayo lo mueve a 2024 para probar el código sin mirar 2025-2026
PLAN = SAL / 'plan_congelado.json'
RUTAS = {'principal': 'datos/intermedios/variables_principal_W4.parquet', 'nuevos': 'datos/intermedios/variables_nuevos_K14.parquet'}
SEM = (0, 1, 2, 3, 4)
N_BOOT = 2000


def verificar_plan():
    assert PLAN.exists(), 'falta el plan congelado'
    sucio = subprocess.run(['git', 'status', '--porcelain', str(PLAN)], capture_output=True, text=True).stdout.strip()
    en_git = subprocess.run(['git', 'log', '--oneline', '--', str(PLAN)], capture_output=True, text=True).stdout.strip()
    assert en_git and not sucio, 'el plan debe estar en un commit y sin cambios antes de correr la prueba final'
    return json.load(open(PLAN, encoding='utf-8'))


def particion(d):
    te = d[d['t0'] >= LIMITE]
    tr = d[(d['fin_h'] < LIMITE) & ~d['user_id'].isin(te['user_id'])]
    assert not set(tr['user_id']) & set(te['user_id'])
    assert tr['fin_h'].max() < LIMITE <= te['t0'].min()
    return tr, te


def fabrica(estudio, nombre):
    todas = {**fabricas(estudio), **FAB}
    return todas[nombre]


def puntuar(tr, te, cols, nombre, estudio):
    """Devuelve las notas en la prueba; los promedios combinan rangos de dos modelos."""
    if nombre.startswith('promedio logística + '):
        otro = nombre.replace('promedio logística + ', '')
        a, _ = puntuar(tr, te, cols, 'logística regularizada', estudio)
        b, m = puntuar(tr, te, cols, otro, estudio)
        return (rankdata(a) + rankdata(b)) / (2 * len(a)), m
    cs = [c for c in cols if tr[c].notna().any() and tr[c].nunique(dropna=True) > 1]
    semillas = (0,) if nombre in ('logística regularizada', 'mayoría (trivial)', 'kNN', 'naive bayes', 'TabPFN v2 (comparación)') else SEM
    p, ultimo = np.zeros(len(te)), None
    for s in semillas:
        ultimo = fabrica(estudio, nombre)(s).fit(tr[cs], tr['y'])
        p += ultimo.predict_proba(te[cs])[:, 1]
    return p / len(semillas), (ultimo, cs)


def metricas(y, p):
    # recall_top usa hoy validacion.senalar_top (exactamente k, empates al azar con semilla fija). El recall_20 y
    # precision_20 publicados de la prueba se calcularon el 2026-11-04 con la versión anterior (argsort sin desempate
    # definido); la prueba no se vuelve a correr, así que esas cifras no se recalculan.
    # El Brier se calculó para todos los puntajes, pero en los promedios de rangos (puntuar con 'promedio logística + ...')
    # el puntaje no es una probabilidad y ese Brier no tiene sentido: el notebook 07 lo muestra vacío (ver README, "Brier").
    r, pr = recall_top(y, p)
    a = roc_auc_score(y, p) if np.ptp(p) > 0 else .5
    return dict(auc=a, ks=ks(y, p), pr_auc=average_precision_score(y, p), recall_20=r, precision_20=pr,
                brier=brier_score_loss(y, np.clip(p, 0, 1)), prevalencia=float(np.mean(y)))


def boot(te, notas, n=N_BOOT, semilla=1):
    """Intervalos por vendedor. `notas` es {nombre: arreglo}; devuelve percentiles de AUC y de diferencias."""
    rng = np.random.default_rng(semilla)
    idx = pd.Series(np.arange(len(te))).groupby(te['user_id'].values).apply(lambda s: s.values)
    y = te['y'].values
    salida = {k: [] for k in notas}
    for _ in range(n):
        s = np.concatenate(idx.iloc[rng.integers(0, len(idx), len(idx))].values)
        if y[s].min() == y[s].max():
            continue
        for k, p in notas.items():
            salida[k].append(roc_auc_score(y[s], p[s]) if np.ptp(p[s]) > 0 else .5)
    return {k: np.array(v) for k, v in salida.items()}


def tercios(entrenamiento, prueba, nombres):
    """Corta en tercios con los valores de entrenamiento; si un valor se repite mucho, quedan menos grupos."""
    bordes = np.unique(np.nanquantile(entrenamiento, [1 / 3, 2 / 3]))
    etiquetas = nombres if len(bordes) == 2 else [nombres[0], nombres[-1]]
    return pd.cut(prueba, [-np.inf, *bordes, np.inf], labels=etiquetas)


def equidad(te, p, grupos):
    # Regla del cuantil, tal como se corrió una sola vez: con empates señala más del 20 %. El resto del proyecto
    # usa validacion.senalar_top (exactamente k). No se cambia aquí porque esta es la constancia de la prueba
    # final ya ejecutada y sus puntajes no se guardaron (ver README, "Selección del 20 %").
    corte = np.quantile(p, .8)
    senal = p >= corte
    filas = []
    for nombre, g in grupos.items():
        for nivel in g.dropna().unique():
            k = (g == nivel).values
            y = te['y'].values[k]
            filas.append(dict(variable=nombre, grupo=str(nivel), filas=int(k.sum()), positivos=int(y.sum()),
                              tasa_real=round(y.mean(), 3), senalados=round(senal[k].mean(), 3),
                              TPR=round(senal[k][y == 1].mean(), 3) if y.sum() else np.nan,
                              FPR=round(senal[k][y == 0].mean(), 3) if (y == 0).sum() else np.nan))
    return pd.DataFrame(filas)


def importancias(modelo_y_cols, te):
    m, cs = modelo_y_cols
    X = te[cs]
    if hasattr(m, 'named_steps'):   # logística en pipeline: coeficiente por valor transformado
        pre = m[:-1].transform(X)
        coef = m[-1].coef_[0]
        nombres = list(cs) + [f'falta_{c}' for c in np.array(cs)[m[0].indicator_.features_]] if m[0].add_indicator else list(cs)
        contrib = np.abs(pre * coef).mean(axis=0)
        return pd.Series(contrib, nombres[:len(contrib)]).sort_values(ascending=False)
    sv = shap.TreeExplainer(m).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    return pd.Series(np.abs(sv).mean(axis=0), cs).sort_values(ascending=False)


def ejecutar(plan, solo_desarrollo=False):
    ini = time.time()
    series = cargar_series()
    deuda_final = pd.read_parquet('datos/intermedios/base/libro_deudas.parquet').sort_values(['user_id', 'date', 'id']).groupby('user_id')['saldo_nuevo'].last()
    tramos = pd.read_parquet('datos/intermedios/tramos_principal.parquet').set_index(['user_id', 't'])['fin']
    resumen = {'plan': plan, 'estudios': {}}
    for estudio, ruta in RUTAS.items():
        cfg = plan[estudio]
        d = cargar(ruta)
        if solo_desarrollo:
            d = d[d['t0'] < LIMITE_DESARROLLO]
        tr, te = particion(d)
        print(f'== {estudio}: entrenamiento {len(tr)} filas ({int(tr.y.sum())} positivos) | prueba {len(te)} filas, '
              f'{int(te.y.sum())} positivos, {te.user_id.nunique()} vendedores, t0 de {te.t0.min().date()} a {te.t0.max().date()}', flush=True)
        todas = columnas(d, ['C', 'I', 'N', 'D', 'M', 'P', 'L', 'T'])
        est, din = dividir(todas)
        cols_final = columnas(d, cfg['grupos'].split('+'))

        evaluar = {'FINAL: ' + cfg['modelo']: (cols_final, cfg['modelo'])}
        for m in cfg['comparaciones']:
            evaluar[m] = (cols_final, m)
        evaluar['hipótesis: estática'] = (est, cfg['modelo_hipotesis'])
        evaluar['hipótesis: estática + dinámica'] = (todas, cfg['modelo_hipotesis'])

        notas, modelos_ajustados, filas = {}, {}, []
        for nombre, (cols, mod) in evaluar.items():
            p, mm = puntuar(tr, te, cols, mod, estudio)
            notas[nombre], modelos_ajustados[nombre] = p, mm
            filas.append(dict(modelo=nombre, n_variables=len(cols), **{k: round(v, 4) for k, v in metricas(te['y'].values, p).items()}))
            print(f'   {nombre}: AUC {filas[-1]["auc"]}  ({time.time() - ini:.0f}s)', flush=True)
        b = boot(te, notas)
        tabla = pd.DataFrame(filas)
        tabla['ic_bajo'] = [round(np.percentile(b[k], 2.5), 4) for k in tabla['modelo']]
        tabla['ic_alto'] = [round(np.percentile(b[k], 97.5), 4) for k in tabla['modelo']]
        tabla.to_csv(SAL / f'resultados_{estudio}.csv', index=False)
        print(tabla.to_string(index=False), flush=True)

        final = 'FINAL: ' + cfg['modelo']
        difs = []
        for a, c in [('logística regularizada', final), ('hipótesis: estática', 'hipótesis: estática + dinámica')] +                 [(x, final) for x in cfg['comparaciones'] if x != 'logística regularizada']:
            if a in b and c in b and a != c:
                dif = b[c] - b[a]
                base = roc_auc_score(te['y'], notas[c]) - (roc_auc_score(te['y'], notas[a]) if np.ptp(notas[a]) > 0 else .5)
                difs.append(dict(contra=a, modelo=c, dif=round(base, 4), ic_bajo=round(np.percentile(dif, 2.5), 4),
                                 ic_alto=round(np.percentile(dif, 97.5), 4), excluye_cero=bool(np.percentile(dif, 2.5) > 0 or np.percentile(dif, 97.5) < 0)))
        difs = pd.DataFrame(difs)
        difs.to_csv(SAL / f'diferencias_{estudio}.csv', index=False)
        print(difs.to_string(index=False), flush=True)

        # Justicia (sección C.5): tercios definidos con el entrenamiento
        grupos = {'índice de desarrollo del cantón': tercios(tr['I_ids'], te['I_ids'], ['menor desarrollo', 'medio', 'mayor desarrollo'])}
        if estudio == 'principal':
            grupos['antigüedad'] = tercios(tr['C_antiguedad'], te['C_antiguedad'], ['menor', 'media', 'mayor'])
        eq = equidad(te, notas[final], grupos)
        eq.to_csv(SAL / f'equidad_{estudio}.csv', index=False)
        brechas = eq.groupby('variable')[['TPR', 'FPR', 'senalados']].agg(lambda s: round(s.max() - s.min(), 3))
        print(eq.to_string(index=False), '\n', brechas.to_string(), flush=True)

        # Qué pesó en la prueba final y si coincide con desarrollo
        # En un promedio, se explica la parte de árboles (la logística se lee por sus coeficientes)
        imp = importancias(modelos_ajustados[final], te)
        imp.head(20).round(4).to_csv(SAL / f'importancia_{estudio}.csv')
        dev = pd.read_csv(f'resultados/paso5/importancia_{estudio}.csv', index_col=0)
        a, c = set(imp.head(15).index), set(dev.head(15).index)
        coinc = round(len(a & c) / len(a | c), 3)

        # Dinero en la prueba
        x = te[['user_id', 't', 't0', 'y', 'r_i']].copy()
        x['score'] = notas[final]
        D, U = [], []
        for f in x.itertuples():
            fechas, s = series[f.user_id]
            i = int(np.searchsorted(fechas.values, np.datetime64(f.t0)))
            j = int(np.searchsorted(fechas.values, np.datetime64(tramos[(f.user_id, f.t)]))) + 1
            U.append(s['utilidad'][i:j].sum())
            deuda = max(deuda_final.get(f.user_id, 0), 0) if pd.notna(f.r_i) else 0
            D.append(max(deuda - max(s['saldo'][i - 1] if i else 0, 0), 0))
        x['D'], x['U'] = D, U
        # Misma regla del cuantil que en equidad(); se conserva como se corrió (ver el comentario de equidad()).
        sel = x[x['score'] >= x['score'].quantile(.8)].sort_values('t0').drop_duplicates(['user_id', 't'])
        total = x.sort_values('t0').drop_duplicates(['user_id', 't'])['D'].sum()
        dinero = dict(vendedores_senalados=len(sel), deuda_capturada_pct=round(100 * sel['D'].sum() / max(total, 1), 1),
                      razon_deuda_ganancia=round(sel['D'].sum() / sel['U'].sum(), 3) if sel['U'].sum() > 0 else None)

        f0 = tabla[tabla['modelo'] == final].iloc[0]
        resumen['estudios'][estudio] = dict(
            prueba=dict(filas=len(te), positivos=int(te.y.sum()), vendedores=int(te.user_id.nunique()), vendedores_positivos=int(te[te.y == 1][['user_id', 't']].drop_duplicates().shape[0])),
            final=dict(modelo=cfg['modelo'], grupos=cfg['grupos'], auc=f0['auc'], ic95=[f0['ic_bajo'], f0['ic_alto']], ks=f0['ks'], pr_auc=f0['pr_auc'],
                       recall_20=f0['recall_20'], precision_20=f0['precision_20'], dentro_rango_literatura=bool(.70 <= f0['auc']),
                       auc_desarrollo=cfg['auc_desarrollo']),
            hipotesis=difs[difs['contra'] == 'hipótesis: estática'].to_dict('records'),
            contra_logistica=difs[difs['contra'] == 'logística regularizada'].to_dict('records'),
            equidad_brechas=brechas.to_dict(), coincidencia_top15_con_desarrollo=coinc, dinero=dinero)
        json.dump(resumen, open(SAL / 'resumen.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
        print(json.dumps(resumen['estudios'][estudio], ensure_ascii=False, default=str), flush=True)
    print('LISTO', round(time.time() - ini), flush=True)


if __name__ == '__main__':
    ejecutar(verificar_plan())
