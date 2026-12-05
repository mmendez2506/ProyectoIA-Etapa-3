# Etapa 3 · Inteligencia Artificial
# Integrantes: María Félix Méndez Abarca y Jozafath Pérez Fernández
# Qué hace: Puntaje, SHAP y avisos de confiabilidad que consulta el agente.
"""Calcula el puntaje de riesgo de un vendedor, su explicación SHAP y los avisos de confiabilidad.

Usa los mismos modelos finales de la Etapa 2 (configuración de diagnostico_modelo.ESTUDIOS):
- principal: logística regularizada con C+M+P.
- nuevos: promedio de rangos de logística y CatBoost con I+N+D+M+P.

Solo se usan fotos anteriores a 2025; la prueba final no se toca. Al agente nunca le llega la etiqueta
ni valores crudos, solo el nivel de cada variable (bajo, medio o alto) y su aporte SHAP. El percentil y
el "señalado" se calculan con predicciones fuera de muestra (GroupKFold por vendedor).

El puntaje no es una probabilidad, solo sirve para ordenar y priorizar la revisión.
"""
import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.model_selection import GroupKFold

SRC = Path(__file__).resolve().parents[1]
RAIZ = Path(os.environ.get('AGENTE_RAIZ', SRC.parent))
sys.path.insert(0, str(SRC))
_cwd = os.getcwd()
os.chdir(RAIZ)  # diagnostico_modelo crea resultados/diagnostico con ruta relativa al importarse
try:
    from diagnostico_modelo import ESTUDIOS, SEMILLAS, catboost  # noqa: E402
    from validacion import LIMITE_DESARROLLO, NOMBRES, cargar, columnas, desarrollo, modelo  # noqa: E402
finally:
    os.chdir(_cwd)

warnings.filterwarnings('ignore')
TIPOS = {'principal': 'principal', 'nuevo': 'nuevos', 'nuevos': 'nuevos'}
PCT_SENALADO = .8          # se señala al 20 % de mayor puntaje, igual que en la Etapa 2
MAX_FALTANTES_REDUCIDA, MAX_FALTANTES_BAJA = .20, .50
PROHIBIDAS = ('y', 'y_abandono', 'deuda', 'cese', 'fin_h', 'corte', 'r_i')   # columnas del desenlace


class VendedorNoEncontrado(Exception):
    pass


class EntradaInvalida(Exception):
    pass


def pct(ref_ordenada, s):
    """Posición (0 a 1) de s dentro de la referencia, con rango medio para empates."""
    n = len(ref_ordenada)
    return (np.searchsorted(ref_ordenada, s, side='left') + np.searchsorted(ref_ordenada, s, side='right') + 1) / 2 / n


def shap_logistica(m, tr, X, cs):
    """SHAP exacto (log-odds) por variable original; el indicador de faltante se suma a su variable.
    Misma fórmula que src/explicabilidad.py."""
    Ztr, Z = m[:-1].transform(tr[cs]), m[:-1].transform(X[cs])
    coef = m[-1].coef_[0]
    phi = (Z - Ztr.mean(axis=0)) * coef
    imp = m[0]
    extra = [f'falta_{cs[i]}' for i in imp.indicator_.features_] if imp.add_indicator else []
    t = pd.DataFrame(phi, columns=list(cs) + extra)
    for n in extra:
        t[n.removeprefix('falta_')] += t.pop(n)
    return t[cs].values


def shap_catboost(cbs, X, cs):
    v = np.mean([c.get_feature_importance(Pool(X[cs]), type='ShapValues') for c in cbs], axis=0)
    return v[:, :-1]


class ServicioRiesgo:
    def __init__(self, usar_cache=True):
        self.usar_cache = usar_cache
        self._est = {}

    def estudio(self, nombre):
        if nombre not in self._est:
            self._est[nombre] = self._preparar(nombre)
        return self._est[nombre]

    def _preparar(self, nombre):
        cfg = ESTUDIOS[nombre]
        ruta = RAIZ / cfg['ruta']
        cache = RAIZ / 'datos' / 'intermedios' / f'agente_cache_{nombre}.joblib'
        d = desarrollo(cargar(ruta))
        if self.usar_cache and cache.exists():
            c = joblib.load(cache)
            if c.get('mtime') == ruta.stat().st_mtime:
                c['d'] = d
                return c
        cols = columnas(d, cfg['grupos'].split('+'))
        tr = d[d['fin_h'] < LIMITE_DESARROLLO].reset_index(drop=True)
        cs = [c for c in cols if tr[c].notna().any() and tr[c].nunique(dropna=True) > 1]
        lg = modelo('logistica', 0).fit(tr[cs], tr['y'])
        conjunto = cfg['tipo'] == 'conjunto'
        cbs = [catboost(s).fit(tr[cs], tr['y']) for s in SEMILLAS] if conjunto else []
        # Referencia fuera de muestra: GroupKFold por vendedor
        oof_lg, oof_cb = np.zeros(len(tr)), np.zeros(len(tr))
        for a, b in GroupKFold(5).split(tr, tr['y'], tr['user_id']):
            m = modelo('logistica', 0).fit(tr.loc[a, cs], tr.loc[a, 'y'])
            oof_lg[b] = m.predict_proba(tr.loc[b, cs])[:, 1]
            if conjunto:
                oof_cb[b] = np.mean([catboost(s).fit(tr.loc[a, cs], tr.loc[a, 'y']).predict_proba(tr.loc[b, cs])[:, 1]
                                     for s in SEMILLAS], axis=0)
        ref_lg = np.sort(oof_lg)
        if conjunto:
            ref_cb = np.sort(oof_cb)
            ref_punt = (pct(ref_lg, oof_lg) + pct(ref_cb, oof_cb)) / 2
        else:
            ref_cb, ref_punt = None, oof_lg
        umbral = float(np.quantile(ref_punt, PCT_SENALADO))
        sen = ref_punt >= umbral
        est = dict(
            nombre=nombre, tipo=cfg['tipo'], grupos=cfg['grupos'], cs=cs, lg=lg, cbs=cbs,
            tr=tr[['user_id', 't0'] + cs], ref_lg=ref_lg, ref_cb=ref_cb, ref_punt=np.sort(ref_punt), umbral=umbral,
            precision_senalados=float(tr['y'].values[sen].mean()), tasa_base=float(tr['y'].mean()),
            recall_senalados=float(tr['y'].values[sen].sum() / max(tr['y'].sum(), 1)),
            minimos=tr[cs].min(), maximos=tr[cs].max(),
            ref_vars={c: np.sort(tr[c].dropna().values) for c in cs}, filas_entrenamiento=len(tr),
            mtime=ruta.stat().st_mtime)
        if self.usar_cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(est, cache)
        est['d'] = d
        return est

    def buscar_foto(self, vendedor_id, tipo='auto', fecha=None):
        if isinstance(vendedor_id, bool):
            raise EntradaInvalida('El identificador del vendedor debe ser un número entero.')
        try:
            if isinstance(vendedor_id, float) and not vendedor_id.is_integer():
                raise ValueError
            vid = int(vendedor_id)
        except (TypeError, ValueError):
            raise EntradaInvalida(f'El identificador del vendedor debe ser un número entero, no {vendedor_id!r}.')
        if vid <= 0:
            raise EntradaInvalida('El identificador del vendedor debe ser un entero positivo.')
        if tipo not in ('auto', 'principal', 'nuevo', 'nuevos'):
            raise EntradaInvalida("tipo_vendedor debe ser 'auto', 'principal' o 'nuevo'.")
        estudios = ['principal', 'nuevos'] if tipo == 'auto' else [TIPOS[tipo]]
        t_fecha = None
        if fecha:
            try:
                t_fecha = pd.Timestamp(fecha)
            except Exception:
                raise EntradaInvalida('La fecha debe tener formato AAAA-MM-DD.')
            if t_fecha >= LIMITE_DESARROLLO:
                raise EntradaInvalida('El agente solo consulta fotos de desarrollo (antes de 2025); '
                                      'la prueba final 2025-2026 no se toca.')
        cands = []
        for e in estudios:
            d = self.estudio(e)['d']
            f = d[d['user_id'] == vid]
            if t_fecha is not None:
                f = f[f['t0'] == t_fecha]
            if len(f):
                i = f['t0'].idxmax()
                cands.append((f.loc[i, 't0'], e, f.loc[i]))
        if not cands:
            raise VendedorNoEncontrado(f'No hay fotos del vendedor {vid} en los datos de desarrollo.')
        cands.sort(key=lambda x: x[0])
        t0, e, fila = cands[-1]
        grupo = 'vendedores nuevos' if e == 'nuevos' else 'vendedores del grupo principal'
        por_que = (f'Se usó el modelo de {grupo} porque la foto más reciente disponible ({t0.date()}) pertenece a ese grupo.'
                   if tipo == 'auto' else f'Se usó el modelo pedido ({e}).')
        return e, fila, por_que

    def _puntuar(self, est, fila):
        cs = est['cs']
        X = pd.DataFrame([fila[cs].astype(float).values], columns=cs)
        p_lg = float(est['lg'].predict_proba(X[cs])[:, 1][0])
        if est['tipo'] != 'conjunto':
            return X, p_lg, pct(est['ref_lg'], p_lg)
        p_cb = float(np.mean([c.predict_proba(X[cs])[:, 1] for c in est['cbs']], axis=0)[0])
        puntaje = (pct(est['ref_lg'], p_lg) + pct(est['ref_cb'], p_cb)) / 2
        return X, puntaje, pct(est['ref_punt'], puntaje)

    def puntaje_directo(self, vendedor_id, tipo='auto', fecha=None):
        """Lo que da el modelo sin pasar por el agente (para comparar en las pruebas)."""
        e, fila, _ = self.buscar_foto(vendedor_id, tipo, fecha)
        return round(float(self._puntuar(self.estudio(e), fila)[1]), 6)

    def consultar(self, vendedor_id, tipo='auto', fecha=None, top=5):
        e, fila, por_que = self.buscar_foto(vendedor_id, tipo, fecha)
        est = self.estudio(e)
        cs = est['cs']
        X, puntaje, percentil = self._puntuar(est, fila)
        phi = shap_logistica(est['lg'], est['tr'], X, cs)
        if est['tipo'] == 'conjunto':
            phi = (phi + shap_catboost(est['cbs'], X, cs)) / 2
        phi = phi[0]
        variables = []
        for j in np.argsort(-np.abs(phi))[:top]:
            c, v = cs[j], X.iloc[0, j]
            if np.isnan(v):
                nivel = 'faltante'
            else:
                p = pct(est['ref_vars'][c], v)
                nivel = 'alto' if p >= 2 / 3 else 'bajo' if p <= 1 / 3 else 'medio'
            variables.append(dict(variable=c, grupo=NOMBRES[c[0]], nivel=nivel,
                                  efecto='sube el riesgo' if phi[j] > 0 else 'baja el riesgo',
                                  aporte_shap=round(float(phi[j]), 4)))
        # Avisos de confiabilidad
        vals = X.iloc[0]
        faltantes = float(vals.isna().mean())
        fuera = [c for c in cs if not np.isnan(vals[c]) and (vals[c] < est['minimos'][c] or vals[c] > est['maximos'][c])]
        if faltantes > MAX_FALTANTES_BAJA or len(fuera) >= 3:
            conf = 'baja'
        elif faltantes > MAX_FALTANTES_REDUCIDA or len(fuera) >= 1:
            conf = 'reducida'
        else:
            conf = 'normal'
        en_entr = bool(((est['tr']['user_id'] == fila['user_id']) & (est['tr']['t0'] == fila['t0'])).any())
        res = dict(
            vendedor_id=int(fila['user_id']), foto=str(fila['t0'].date()), modelo=e,
            por_que_modelo=por_que,
            puntaje=round(float(puntaje), 6),
            percentil=round(float(percentil), 4),
            senalado=bool(puntaje >= est['umbral']),
            variables_principales=variables,
            confiabilidad=conf, pct_faltantes=round(100 * faltantes, 1),
            fuera_de_rango=fuera[:5], n_fuera_de_rango=len(fuera),
            en_entrenamiento=en_entr,
            contexto=dict(
                senalados_que_abandonan_pct=round(100 * est['precision_senalados'], 1),
                tasa_base_pct=round(100 * est['tasa_base'], 1),
                abandonos_capturados_pct=round(100 * est['recall_senalados'], 1),
                nota='Estimado con predicciones fuera de muestra sobre datos de desarrollo (2022-2024).'),
            aviso='El puntaje sirve para priorizar revisión; no es la probabilidad de que abandone ni indica causas.')
        assert not set(res) & set(PROHIBIDAS), 'la respuesta no debe incluir el desenlace'
        return res

    def info_modelo(self, tipo='principal'):
        if tipo not in TIPOS:
            raise EntradaInvalida("tipo debe ser 'principal' o 'nuevo'.")
        e = TIPOS[tipo]
        est = self.estudio(e)
        diag = json.loads((RAIZ / 'resultados/diagnostico/resumen.json').read_text(encoding='utf-8'))[e]
        c = diag['errores']['conteo']
        tp, fp, fn = c['verdadero positivo'], c['falso positivo'], c['falso negativo']
        prueba = json.loads((RAIZ / 'resultados/prueba_final/resumen.json').read_text(encoding='utf-8'))['estudios'][e]['final']
        return dict(
            modelo=e,
            descripcion='logística regularizada (C+M+P)' if e == 'principal' else 'promedio de rangos de logística y CatBoost (I+N+D+M+P)',
            filas_de_entrenamiento=est['filas_entrenamiento'], variables_usadas=len(est['cs']),
            auc_desarrollo=diag['sobreajuste']['auc_val_final'], auc_prueba_final_2025_2026=prueba['auc'],
            intervalo_95_prueba=prueba['ic95'],
            al_senalar_el_20_pct_en_desarrollo=dict(
                abandonos_capturados_pct=round(100 * tp / (tp + fn), 1),
                senalados_que_abandonan_pct=round(100 * tp / (tp + fp), 1)),
            limitaciones=['Pocos casos positivos.', 'Muchos señalados no abandonan (falsos positivos).',
                          'El puntaje describe correlaciones, no causas.', 'Entrenado con datos hasta 2024.'])
