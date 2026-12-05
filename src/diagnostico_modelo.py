"""Diagnóstico del modelo (rúbrica 2.2.5): curvas de aprendizaje, sobreajuste, análisis de errores y costo de la búsqueda.

SOLO usa fotos de desarrollo (t0 < 2025). Nunca toca la prueba final 2025-2026.
Uso (desde la raíz del repo):  python src/diagnostico_modelo.py
Salidas: resultados/diagnostico/*.png, *.csv y resumen.json
"""
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from validacion import cargar, columnas, desarrollo, modelo, particiones, recall_top, senalar_top  # noqa: E402

warnings.filterwarnings('ignore')
SAL = Path('resultados/diagnostico')
SAL.mkdir(parents=True, exist_ok=True)
# Configuración elegida (plan congelado): grupos y modelo de cada estudio
ESTUDIOS = {
    'principal': dict(ruta='datos/intermedios/variables_principal_W4.parquet', grupos='C+M+P', tipo='logistica'),
    'nuevos': dict(ruta='datos/intermedios/variables_nuevos_K14.parquet', grupos='I+N+D+M+P', tipo='conjunto'),
}
FRACCIONES = (.1, .2, .35, .5, .75, 1.0)
SEMILLAS = (0, 1, 2, 3, 4)


def auc_seguro(y, p):
    return roc_auc_score(y, p) if len(set(y)) > 1 else np.nan


def catboost(semilla):
    """Mismos parámetros que el modelo final de vendedores nuevos."""
    return CatBoostClassifier(iterations=500, depth=4, learning_rate=.03, l2_leaf_reg=5, auto_class_weights='Balanced',
                              random_seed=semilla, verbose=0, thread_count=4)


def puntuar_par(tipo, tr, te, cs, semilla, n_semillas_cb=1):
    """Notas en entrenamiento y evaluación. 'conjunto' = promedio de rangos de logística y CatBoost (modelo final de nuevos)."""
    if tipo != 'conjunto':
        m = modelo(tipo, semilla).fit(tr[cs], tr['y'])
        return m.predict_proba(tr[cs])[:, 1], m.predict_proba(te[cs])[:, 1]
    lg = modelo('logistica', 0).fit(tr[cs], tr['y'])
    cbs = [catboost(semilla + k).fit(tr[cs], tr['y']) for k in range(n_semillas_cb)]
    def nota(X):
        a = lg.predict_proba(X[cs])[:, 1]
        b = np.mean([c.predict_proba(X[cs])[:, 1] for c in cbs], axis=0)
        return (rankdata(a) + rankdata(b)) / (2 * len(a))
    return nota(tr), nota(te)


def curva_aprendizaje(d, cols, tipo):
    """Para cada bloque y fracción de vendedores de entrenamiento: AUC en entrenamiento y en validación."""
    filas = []
    for bloque, tr, te in particiones(d):
        usuarios = tr['user_id'].unique()
        for f in FRACCIONES:
            for s in SEMILLAS:
                rng = np.random.default_rng(s)
                sub = rng.choice(usuarios, max(2, int(len(usuarios) * f)), replace=False)
                t = tr[tr['user_id'].isin(sub)]
                cs = [c for c in cols if t[c].notna().any() and t[c].nunique(dropna=True) > 1]
                if t['y'].nunique() < 2 or not cs:
                    continue
                # El modelo final de nuevos promedia cinco CatBoost (semillas 0 a 4); aquí la semilla s solo elige los vendedores
                p_tr, p_te = puntuar_par(tipo, t, te, cs, s if tipo != 'conjunto' else 0, n_semillas_cb=len(SEMILLAS) if tipo == 'conjunto' else 1)
                filas.append(dict(bloque=bloque, fraccion=f, semilla=s, n_filas=len(t),
                                  auc_train=auc_seguro(t['y'], p_tr), auc_val=auc_seguro(te['y'], p_te)))
    return pd.DataFrame(filas)


def graficar(curva, estudio):
    g = curva.groupby('fraccion').agg(n=('n_filas', 'mean'), tr=('auc_train', 'mean'), va=('auc_val', 'mean'),
                                      va_sd=('auc_val', 'std')).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(g['n'], g['tr'], 'o-', label='entrenamiento')
    ax.plot(g['n'], g['va'], 's-', label='validación (bloques futuros)')
    ax.fill_between(g['n'], g['va'] - g['va_sd'], g['va'] + g['va_sd'], alpha=.2)
    ax.axhline(.5, ls=':', c='gray')
    ax.set_xlabel('filas de entrenamiento (promedio de bloques)')
    ax.set_ylabel('AUC')
    ax.set_title(f'Curva de aprendizaje: {estudio}')
    ax.legend()
    fig.tight_layout()
    fig.savefig(SAL / f'curva_aprendizaje_{estudio}.png', dpi=200)
    plt.close(fig)
    return g


def diagnostico(g):
    """Brecha entre entrenamiento y validación y pendiente final de la curva de validación."""
    brecha = float(g['tr'].iloc[-1] - g['va'].iloc[-1])
    pendiente = float(g['va'].iloc[-1] - g['va'].iloc[-3])
    if g['va'].iloc[-1] < .6 and brecha < .1:
        veredicto = 'subajuste (ambas curvas bajas y juntas)'
    elif brecha > .15:
        veredicto = 'sobreajuste (brecha grande entre entrenamiento y validación)'
    else:
        veredicto = 'ajuste razonable (brecha moderada)'
    return dict(auc_train_final=round(float(g['tr'].iloc[-1]), 4), auc_val_final=round(float(g['va'].iloc[-1]), 4),
                brecha=round(brecha, 4), mejora_ultimo_tramo=round(pendiente, 4),
                lectura_pendiente='más datos aún ayudarían' if pendiente > .01 else 'la curva ya se aplanó',
                veredicto=veredicto)


def errores(d, cols, tipo, estudio, pct=.2):
    """Falsos positivos y negativos con el 20% más riesgoso de cada bloque como señalados (senalar_top: exactamente k)."""
    partes = []
    for bloque, tr, te in particiones(d):
        cs = [c for c in cols if tr[c].notna().any() and tr[c].nunique(dropna=True) > 1]
        p = puntuar_par(tipo, tr, te, cs, 0, n_semillas_cb=len(SEMILLAS))[1] if tipo == 'conjunto' else \
            np.mean([puntuar_par(tipo, tr, te, cs, s)[1] for s in SEMILLAS], axis=0)
        x = te.copy()
        x['score'], x['bloque'] = p, bloque
        x['senalado'] = senalar_top(p, pct)
        partes.append(x)
    x = pd.concat(partes, ignore_index=True)
    x['tipo'] = np.select([x.senalado & (x.y == 1), x.senalado & (x.y == 0), ~x.senalado & (x.y == 1)],
                          ['verdadero positivo', 'falso positivo', 'falso negativo'], 'verdadero negativo')
    resumen = x['tipo'].value_counts().to_dict()
    # Perfil: medianas de las variables que más pesan, por tipo de acierto/error
    num = [c for c in cols if pd.api.types.is_numeric_dtype(x[c])]
    perfil = x.groupby('tipo')[num].median().T
    perfil['dif_FN_vs_VP'] = perfil.get('falso negativo', np.nan) - perfil.get('verdadero positivo', np.nan)
    perfil['dif_FP_vs_VN'] = perfil.get('falso positivo', np.nan) - perfil.get('verdadero negativo', np.nan)
    perfil.to_csv(SAL / f'perfil_errores_{estudio}.csv')
    # Casos límite: los 15 FP más seguros y los 15 FN más seguros (score más bajo siendo positivo)
    cols_caso = ['user_id', 't0', 'bloque', 'score', 'y'] + num[:0]
    x[x.tipo == 'falso positivo'].nlargest(15, 'score')[cols_caso].to_csv(SAL / f'casos_FP_{estudio}.csv', index=False)
    x[x.tipo == 'falso negativo'].nsmallest(15, 'score')[cols_caso].to_csv(SAL / f'casos_FN_{estudio}.csv', index=False)
    # ¿Los FP son "positivos tardíos"? vendedores señalados sin deuda que SÍ tuvieron deuda antes
    extra = {}
    if 'M_tuvo_deuda_antes' in x:
        for t in ('falso positivo', 'falso negativo', 'verdadero positivo'):
            extra[f'pct_con_deuda_previa_{t}'] = round(float(x.loc[x.tipo == t, 'M_tuvo_deuda_antes'].mean()), 3)
    if 'C_antiguedad' in x:
        for t in ('falso positivo', 'falso negativo', 'verdadero positivo', 'verdadero negativo'):
            extra[f'antiguedad_mediana_{t}'] = round(float(x.loc[x.tipo == t, 'C_antiguedad'].median()), 1)
    # Vendedores reincidentes en error (mismo user_id falla en varias fotos)
    fp_u = x[x.tipo == 'falso positivo'].groupby('user_id').size()
    extra['vendedores_con_FP_en_2+_fotos'] = int((fp_u >= 2).sum())
    return dict(conteo=resumen, **extra)


def costo_busqueda(d, cols, tipo):
    """Tiempo de UN ajuste, para estimar el costo de la búsqueda aleatoria (40 de 2,304 combinaciones)."""
    _, tr, te = next(iter(particiones(d)))
    cs = [c for c in cols if tr[c].notna().any() and tr[c].nunique(dropna=True) > 1]
    ini = time.time()
    modelo('lgb', 0, dict(n_estimators=800, num_leaves=15, learning_rate=.05)).fit(tr[cs], tr['y'])
    peor = time.time() - ini
    ini = time.time()
    modelo('lgb', 0).fit(tr[cs], tr['y'])
    base = time.time() - ini
    return dict(segundos_un_ajuste_base=round(base, 2), segundos_un_ajuste_mas_costoso=round(peor, 2),
                combinaciones_espacio=4 * 4 * 4 * 4 * 3 * 3, combinaciones_evaluadas=40,
                ajustes_por_combinacion='4 bloques (cada combinación se evalúa en los 4 bloques)',
                cota_superior_segundos=round(40 * 4 * peor, 1))


if __name__ == '__main__':
    out = {}
    for est, cfg in ESTUDIOS.items():
        d = desarrollo(cargar(cfg['ruta']))
        cols = columnas(d, cfg['grupos'].split('+'))
        print(f'== {est}: {len(d)} filas, {len(cols)} variables', flush=True)
        curva = curva_aprendizaje(d, cols, cfg['tipo'])
        curva.to_csv(SAL / f'curva_aprendizaje_{est}.csv', index=False)
        g = graficar(curva, est)
        out[est] = dict(sobreajuste=diagnostico(g), errores=errores(d, cols, cfg['tipo'], est),
                        costo_busqueda=costo_busqueda(d, cols, cfg['tipo']))
        print(json.dumps(out[est], indent=1, ensure_ascii=False), flush=True)
    json.dump(out, open(SAL / 'resumen.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
