"""Explicabilidad (SHAP) de los dos modelos finales, solo con datos de desarrollo (t0 < 2025).

- Principal: logística regularizada sobre C+M+P. SHAP exacto en log-odds: en un modelo lineal la contribución de
  cada variable es coef · (valor transformado − media de entrenamiento). El indicador de faltante `falta_X` se suma a X.
- Nuevos: promedio de rangos de la logística y de CatBoost (5 semillas) sobre I+N+D+M+P. El rango depende del lote,
  así que se explica f(x) = rango que tendría x dentro de su bloque de evaluación: para las filas reales reproduce
  exactamente el puntaje del modelo. f se explica con shap.PermutationExplainer (independiente del modelo). Como
  complemento se calcula el SHAP de cada componente (logística exacta y TreeSHAP nativo de CatBoost).

En cada uno de los 4 bloques se entrena con su entrenamiento y se explica su evaluación, como en la validación.
SHAP explica al modelo, no causas. Nunca toca la prueba final.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from catboost import Pool  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from diagnostico_modelo import ESTUDIOS, SEMILLAS, catboost  # noqa: E402
from division_dinamica import tipo  # noqa: E402
from validacion import NOMBRES, cargar, columnas, desarrollo, modelo, particiones, senalar_top  # noqa: E402

warnings.filterwarnings('ignore')
SAL = Path('resultados/explicabilidad')
SAL.mkdir(parents=True, exist_ok=True)
N_FONDO = 100        # filas de entrenamiento que hacen de fondo en el explicador por permutaciones
EVALS = 300          # evaluaciones por fila del explicador por permutaciones (≥ 2·variables + 1)
TOP = 15


# ---------- Modelos ----------

def ajustar_logistica(tr, cs):
    return modelo('logistica', 0).fit(tr[cs], tr['y'])


def nombres_transformados(m, cs):
    imp = m[0]
    extra = [f'falta_{cs[i]}' for i in imp.indicator_.features_] if imp.add_indicator else []
    return list(cs) + extra


def shap_logistica(m, tr, X, cs):
    """SHAP exacto (log-odds) por variable original; el indicador de faltante se suma a su variable."""
    Ztr, Z = m[:-1].transform(tr[cs]), m[:-1].transform(X[cs])
    coef = m[-1].coef_[0]
    phi = (Z - Ztr.mean(axis=0)) * coef
    base = float(m[-1].intercept_[0] + Ztr.mean(axis=0) @ coef)
    nombres = nombres_transformados(m, cs)
    t = pd.DataFrame(phi, columns=nombres)
    for n in nombres[len(cs):]:
        t[n.removeprefix('falta_')] += t.pop(n)
    t = t[cs]
    logit = np.log(m.predict_proba(X[cs])[:, 1] / (1 - m.predict_proba(X[cs])[:, 1]))
    assert np.allclose(t.sum(axis=1) + base, logit, atol=1e-6), 'la suma de SHAP no reconstruye el log-odds'
    return t.values, base


def shap_catboost(cbs, X, cs):
    """TreeSHAP nativo de CatBoost (log-odds), promedio de las semillas."""
    vals = [c.get_feature_importance(Pool(X[cs]), type='ShapValues') for c in cbs]
    v = np.mean(vals, axis=0)
    return v[:, :-1], float(v[0, -1])


def rango_en_lote(ref):
    """Rango medio (como rankdata) que tendría cada puntaje dentro del lote de referencia, dividido entre n."""
    ref = np.sort(np.asarray(ref))
    n = len(ref)

    def f(s):
        menores = np.searchsorted(ref, s, side='left')
        hasta = np.searchsorted(ref, s, side='right')
        return (menores + hasta + 1) / 2 / n
    return f


def conjunto(tr, te, cs):
    """Modelo final de nuevos y la función por observación que reproduce su puntaje en el bloque.

    Las probabilidades se redondean a 10 decimales antes de ordenar: CatBoost da diferencias del orden de 1e-16
    según el tamaño del lote, y en un rango eso basta para cambiar de lugar dos puntajes casi empatados.
    """
    lg = ajustar_logistica(tr, cs)
    cbs = [catboost(s).fit(tr[cs], tr['y']) for s in SEMILLAS]
    p_lg = lambda X: np.round(lg.predict_proba(X)[:, 1], 10)
    p_cb = lambda X: np.round(np.mean([c.predict_proba(X)[:, 1] for c in cbs], axis=0), 10)
    a, b = p_lg(te[cs]), p_cb(te[cs])
    real = (rankdata(a) + rankdata(b)) / (2 * len(a))          # puntaje tal como lo calcula el modelo final
    Fa, Fb = rango_en_lote(a), rango_en_lote(b)

    def f(X):
        X = pd.DataFrame(X, columns=cs)
        return (Fa(p_lg(X)) + Fb(p_cb(X))) / 2
    dif = np.abs(f(te[cs].values) - real)
    assert dif.max() <= 1 / len(a), 'f no reproduce el puntaje del promedio de rangos'
    return f, real, lg, cbs


# ---------- Resúmenes ----------

def importancia(phi, cs):
    return pd.Series(np.abs(phi).mean(axis=0), index=cs)


def signo(phi, X, cs):
    """Correlación entre el valor de la variable y su SHAP: + sube el riesgo al crecer, − lo baja."""
    out = {}
    for j, c in enumerate(cs):
        x = X[c].values.astype(float)
        ok = ~np.isnan(x)
        out[c] = float(np.corrcoef(x[ok], phi[ok, j])[0, 1]) if ok.sum() > 2 and np.ptp(x[ok]) > 0 and np.ptp(phi[ok, j]) > 0 else np.nan
    return pd.Series(out)


def estabilidad(por_bloque):
    """Spearman medio entre los rangos de importancia de los bloques y Jaccard medio del top 15."""
    t = pd.concat(por_bloque, axis=1)
    r = t.rank(ascending=False)
    sp = [spearmanr(r.iloc[:, i], r.iloc[:, j]).correlation for i in range(r.shape[1]) for j in range(i + 1, r.shape[1])]
    tops = [set(t[c].sort_values(ascending=False).head(TOP).index) for c in t.columns]
    jac = [len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1:]]
    return dict(spearman_rangos=round(float(np.mean(sp)), 3), jaccard_top15=round(float(np.mean(jac)), 3))


def por_grupo(imp):
    g = imp.groupby(imp.index.str[0]).sum()
    return (g / g.sum()).sort_values(ascending=False)


def peso_por_tipo(imp):
    """Peso SHAP de las variables dinámicas y estáticas según division_dinamica.tipo (por lo que mide cada variable,
    no por la letra de su grupo). Una variable de dinero o de producto puede ser dinámica (p. ej. una pendiente)."""
    t = pd.Series([tipo(c) for c in imp.index], index=imp.index)
    din = imp[t != 'estática']
    total = imp.sum()
    return dict(
        dinamicas=round(float(din.sum() / total), 3), estaticas=round(float(1 - din.sum() / total), 3),
        por_clase={k: round(float(imp[t == k].sum() / total), 3) for k in sorted(set(t))},
        variables_dinamicas=[dict(variable=c, clase=t[c], puesto=int(imp.rank(ascending=False)[c]),
                                  peso=round(float(v / total), 4)) for c, v in din.sort_values(ascending=False).items()])


def graficar_global(imp, sg, estudio, unidad):
    top = imp.sort_values(ascending=False).head(TOP)[::-1]
    colores = ['#c0392b' if sg.get(c, 0) > 0 else '#2471a3' for c in top.index]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color=colores)
    ax.set_xlabel(f'|SHAP| medio ({unidad})')
    ax.set_title(f'{estudio}: las {TOP} variables que más pesan\nrojo: más valor sube el riesgo; azul: lo baja')
    fig.tight_layout()
    fig.savefig(SAL / f'global_{estudio}.png', dpi=130)
    plt.close(fig)


def graficar_beeswarm(phi, X, cs, estudio):
    e = shap.Explanation(values=phi, data=X[cs].values, feature_names=cs)
    shap.plots.beeswarm(e, max_display=TOP, show=False)
    plt.gcf().set_size_inches(9, 7)
    plt.tight_layout()
    plt.savefig(SAL / f'beeswarm_{estudio}.png', dpi=130)
    plt.close('all')


def graficar_caso(phi, base, x, cs, estudio, etiqueta, titulo):
    e = shap.Explanation(values=phi, base_values=base, data=x, feature_names=cs)
    shap.plots.waterfall(e, max_display=11, show=False)
    plt.gcf().set_size_inches(9, 6)
    plt.title(titulo, fontsize=10)
    plt.tight_layout()
    plt.savefig(SAL / f'caso_{estudio}_{etiqueta}.png', dpi=130)
    plt.close('all')


def casos(x, phi, base, cs, estudio, unidad):
    """El verdadero positivo y el falso positivo con mayor puntaje (señalados con senalar_top en su bloque)."""
    salida = {}
    for etiqueta, cond, nombre in (('A', (x.senalado) & (x.y == 1), 'verdadero positivo'),
                                   ('B', (x.senalado) & (x.y == 0), 'falso positivo')):
        i = int(x[cond]['score'].idxmax())
        fila = x.loc[i]
        top = pd.Series(phi[i], index=cs).sort_values(key=np.abs, ascending=False).head(5)
        titulo = f'{estudio}, caso {etiqueta}: {nombre}\npuntaje {fila.score:.3f}, bloque {fila.bloque}, SHAP en {unidad}'
        graficar_caso(phi[i], base[i], x.loc[i, cs].values.astype(float), cs, estudio, etiqueta, titulo)
        salida[etiqueta] = dict(tipo=nombre, bloque=fila.bloque, puntaje=round(float(fila.score), 4),
                                principales=[dict(variable=c, valor=None if pd.isna(x.loc[i, c]) else round(float(x.loc[i, c]), 4),
                                                  shap=round(float(v), 4)) for c, v in top.items()])
    return salida


# ---------- Estudios ----------

def explicar(estudio):
    cfg = ESTUDIOS[estudio]
    d = desarrollo(cargar(cfg['ruta']))
    cols = columnas(d, cfg['grupos'].split('+'))
    partes, phis, bases, por_bloque, comp = [], [], [], [], {'logística': [], 'catboost': []}
    aucs, coinciden, descuadre = [], [], []
    for bloque, tr, te in particiones(d):
        ini = time.time()
        cs = [c for c in cols if tr[c].notna().any() and tr[c].nunique(dropna=True) > 1]
        if cfg['tipo'] == 'logistica':
            m = ajustar_logistica(tr, cs)
            phi, base = shap_logistica(m, tr, te, cs)
            score = m.predict_proba(te[cs])[:, 1]
            base = np.full(len(te), base)
        else:
            f, score, lg, cbs = conjunto(tr, te, cs)
            fondo = tr[cs].sample(min(N_FONDO, len(tr)), random_state=0).values
            ex = shap.PermutationExplainer(f, shap.maskers.Independent(fondo, max_samples=N_FONDO), seed=0)
            sv = ex(te[cs].values, max_evals=max(EVALS, 2 * len(cs) + 1), silent=True)
            phi, base = sv.values, np.asarray(sv.base_values, dtype=float)
            explicado = f(te[cs].values)
            suma = np.abs(phi.sum(axis=1) + base - explicado)
            assert suma.max() <= 1 / len(te), 'SHAP del conjunto no suma el puntaje explicado'
            coinciden.append(float(np.mean(np.abs(explicado - score) < 1e-9)))
            descuadre.append(float(suma.max()))
            comp['logística'].append(importancia(shap_logistica(lg, tr, te, cs)[0], cs))
            comp['catboost'].append(importancia(shap_catboost(cbs, te, cs)[0], cs))
        # Mismas columnas en todos los bloques (las que faltan en un bloque aportan 0)
        phi = pd.DataFrame(phi, columns=cs).reindex(columns=cols, fill_value=0.0).values
        x = te[['user_id', 't0', 'y'] + cols].copy()
        x['score'], x['bloque'], x['senalado'] = score, bloque, senalar_top(score)
        aucs.append(roc_auc_score(te['y'], score))
        partes.append(x)
        phis.append(phi)
        bases.append(base)
        por_bloque.append(importancia(phi, cols).rename(bloque))
        print(f'  {estudio} {bloque}: {len(te)} filas, {len(cs)} variables, {time.time() - ini:.0f}s', flush=True)

    x = pd.concat(partes, ignore_index=True)
    phi, base = np.vstack(phis), np.concatenate(bases)
    unidad = 'log-odds' if cfg['tipo'] == 'logistica' else 'puntos de rango (0 a 1)'
    imp, sg = importancia(phi, cols), signo(phi, x, cols)
    tabla = pd.DataFrame({'shap_abs_medio': imp, 'signo': sg, 'grupo': [NOMBRES[c[0]] for c in cols]}).sort_values('shap_abs_medio', ascending=False)
    tabla.round(5).to_csv(SAL / f'importancia_{estudio}.csv')
    graficar_global(imp, sg, estudio, unidad)
    graficar_beeswarm(phi, x, cols, estudio)
    grupos = por_grupo(imp)

    res = dict(modelo='logística regularizada' if cfg['tipo'] == 'logistica' else 'promedio de rangos logística + catboost (5 semillas)',
               grupos=cfg['grupos'], unidad_shap=unidad, filas_explicadas=len(x), auc_medio_bloques=round(float(np.mean(aucs)), 4),
               top15=[dict(variable=c, grupo=r.grupo, shap_abs_medio=round(float(r.shap_abs_medio), 5),
                           signo=None if pd.isna(r.signo) else round(float(r.signo), 2)) for c, r in tabla.head(TOP).iterrows()],
               peso_por_grupo={NOMBRES[k]: round(float(v), 3) for k, v in grupos.items()},
               peso_por_tipo=peso_por_tipo(imp),
               estabilidad_entre_bloques=estabilidad(por_bloque),
               casos=casos(x, phi, base, cols, estudio, unidad))
    if coinciden:
        res['control_conjunto'] = dict(
            filas_donde_f_iguala_al_puntaje_real=round(float(np.mean(coinciden)), 4),
            max_descuadre_suma_shap=round(float(max(descuadre)), 5),
            nota='f = rango dentro del bloque; difiere del puntaje real a lo sumo en un escalón de rango por empates numéricos')
    if comp['logística']:
        il, ic = pd.concat(comp['logística'], axis=1).mean(axis=1), pd.concat(comp['catboost'], axis=1).mean(axis=1)
        il, ic = il.reindex(cols).fillna(0), ic.reindex(cols).fillna(0)
        top_l, top_c = set(il.nlargest(TOP).index), set(ic.nlargest(TOP).index)
        res['componentes'] = dict(
            spearman_logistica_vs_catboost=round(float(spearmanr(il, ic).correlation), 3),
            spearman_conjunto_vs_logistica=round(float(spearmanr(imp, il).correlation), 3),
            spearman_conjunto_vs_catboost=round(float(spearmanr(imp, ic).correlation), 3),
            jaccard_top15_logistica_vs_catboost=round(len(top_l & top_c) / len(top_l | top_c), 3),
            top5_logistica=list(il.nlargest(5).index), top5_catboost=list(ic.nlargest(5).index),
            peso_por_grupo_logistica={NOMBRES[k]: round(float(v), 3) for k, v in por_grupo(il).items()},
            peso_por_grupo_catboost={NOMBRES[k]: round(float(v), 3) for k, v in por_grupo(ic).items()})
    return res


if __name__ == '__main__':
    ini = time.time()
    out = {}
    for estudio in ESTUDIOS:
        print(f'== {estudio}', flush=True)
        out[estudio] = explicar(estudio)
        print(json.dumps({k: v for k, v in out[estudio].items() if k != 'casos'}, indent=1, ensure_ascii=False), flush=True)
    out['nota'] = ('Solo datos de desarrollo (t0 < 2025): en cada bloque se entrena con su entrenamiento y se explica su evaluación. '
                   'SHAP explica al modelo, no causas. Principal en log-odds (SHAP exacto de la logística); nuevos en puntos de rango '
                   '(PermutationExplainer sobre el rango dentro del bloque, que reproduce el puntaje del promedio de rangos).')
    json.dump(out, open(SAL / 'resumen.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'listo en {time.time() - ini:.0f}s', flush=True)
