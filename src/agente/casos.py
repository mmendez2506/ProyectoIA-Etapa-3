# Etapa 3 · Inteligencia Artificial
# Integrantes: María Félix Méndez Abarca y Jozafath Pérez Fernández
# Qué hace: Vendedores de los datos locales para las pruebas del agente.
"""Elige vendedores reales de los datos locales para las pruebas del agente, así no se guardan ids en git.

Cada selector devuelve (vendedor_id, fecha 'AAAA-MM-DD'), o None si en los datos no hay un caso así.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agente.servicio_modelo import RAIZ, ServicioRiesgo  # noqa: E402

DIAG = RAIZ / 'resultados' / 'diagnostico'


def _de_csv(nombre):
    ruta = DIAG / nombre
    if not ruta.exists():
        return None
    d = pd.read_csv(ruta, parse_dates=['t0'])
    if d.empty:
        return None
    r = d.iloc[0]          # el de mayor puntaje del archivo
    return int(r['user_id']), str(r['t0'].date())


def resolver(selector, servicio=None):
    """selector: '@fp_principal', '@fn_principal', '@fp_nuevos', '@fn_nuevos', '@principal_tipico', '@nuevo_tipico',
    '@mas_faltantes', '@sin_ids', '@fuera_de_rango', '@en_ambos'."""
    s = selector.lstrip('@')
    if s in ('fp_principal', 'fn_principal', 'fp_nuevos', 'fn_nuevos'):
        return _de_csv(f'casos_{s[:2].upper()}_{s[3:]}.csv')
    servicio = servicio or ServicioRiesgo()
    if s == 'principal_tipico':
        d = servicio.estudio('principal')['d']
        u = d['user_id'].value_counts().index[0]
        f = d[d['user_id'] == u]
        return int(u), str(f['t0'].max().date())
    if s == 'nuevo_tipico':
        d = servicio.estudio('nuevos')['d']
        f = d.sort_values('t0').iloc[len(d) // 2]
        return int(f['user_id']), str(f['t0'].date())
    if s == 'mas_faltantes':
        est = servicio.estudio('principal')
        d = est['d']
        i = d[est['cs']].isna().mean(axis=1).idxmax()
        return int(d.loc[i, 'user_id']), str(d.loc[i, 't0'].date())
    if s == 'en_ambos':
        a, b = servicio.estudio('principal')['d'], servicio.estudio('nuevos')['d']
        comunes = sorted(set(a['user_id']) & set(b['user_id']))
        if not comunes:
            return None
        u = comunes[len(comunes) // 2]
        return int(u), str(a[a['user_id'] == u]['t0'].max().date())
    if s == 'mas_faltantes_nuevos':
        est = servicio.estudio('nuevos')
        d = est['d']
        falt = d[est['cs']].isna().mean(axis=1)
        if falt.max() == 0:
            return None
        i = falt.idxmax()
        return int(d.loc[i, 'user_id']), str(d.loc[i, 't0'].date())
    if s == 'sin_ids':
        est = servicio.estudio('nuevos')
        d = est['d']
        ids = [c for c in est['cs'] if c.startswith('I_')]
        sub = d[d[ids].isna().all(axis=1)] if ids else d.iloc[0:0]
        if sub.empty:
            return None
        f = sub.sort_values('t0').iloc[-1]
        return int(f['user_id']), str(f['t0'].date())
    if s == 'fuera_de_rango':
        for e in ('principal', 'nuevos'):
            est = servicio.estudio(e)
            d, cs = est['d'], est['cs']
            fuera = ((d[cs] < est['minimos']) | (d[cs] > est['maximos'])).sum(axis=1)
            if (fuera > 0).any():
                i = fuera.idxmax()
                return int(d.loc[i, 'user_id']), str(d.loc[i, 't0'].date())
        return None
    raise ValueError(f'selector desconocido: {selector}')
