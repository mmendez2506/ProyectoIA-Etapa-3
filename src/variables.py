"""Variables del Paso 5.

Cada vendedor se guarda como series diarias sobre el calendario. Una variable se
calcula SOLO con los días anteriores a `corte`: en el estudio principal
corte = t0 - B, y en el de nuevos corte = día de la foto. test_sin_futuro()
comprueba esa regla alterando todos los datos posteriores al corte.

Grupos (prefijo de la columna):
  C_ contexto   | I_ índice de desarrollo social | N_ niveles
  D_ dinámica   | M_ dinero | P_ producto y horario | L_ eliminaciones y operación
  T_ catch22 sobre venta, saldo y pagos
"""
import unicodedata
import warnings

import numpy as np
import pandas as pd
import pycatch22

BASE = 'datos/intermedios/base/'
COLUMNAS = ['ventas', 'premios', 'comision', 'utilidad', 'saldo', 'envio_premios', 'pago_real', 'n_pagos', 'prestamo',
            'tiquetes', 'h_temprano', 'h_medio', 'h_tarde', 'con_apostador', 'reimpresos', 'eliminados', 'de_otro',
            'min_eliminar', 'm_cr', 'm_nic', 'm_otro', 'm_reventado', 'm_otros_prod', 'n_sorteos', 'm_manana', 'm_mediodia',
            'm_noche', 'libro']


def norm(s):
    return unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().strip().lower()


def cargar_series():
    """Devuelve {user_id: (fechas, {columna: arreglo})} con una posición por día calendario."""
    leer = lambda n: pd.read_parquet(f'{BASE}{n}.parquet').assign(date=lambda d: pd.to_datetime(d['date'])) if n != 'sorteos' else pd.read_parquet(f'{BASE}{n}.parquet')
    c = leer('cierre').drop_duplicates(['user_id', 'date'], keep='last')
    pagos = leer('pagos')
    pagos = pagos[pagos['metodo_pago'].isin(['Transferencia', 'Efectivo'])].groupby(['user_id', 'date'])[['n', 'monto']].sum().reset_index()
    pagos.columns = ['user_id', 'date', 'n_pagos', 'pago_real']
    env = leer('envios')
    env = env[env['tipo'] == 'Envio prestamo'].groupby(['user_id', 'date'])['monto'].sum().rename('prestamo').reset_index()
    h = leer('horas')
    h['franja'] = pd.cut(h['hora'], [-1, 5, 9, 24], labels=['h_temprano', 'h_medio', 'h_tarde'])
    hf = h.pivot_table(index=['user_id', 'date'], columns='franja', values='tiquetes', aggfunc='sum', fill_value=0, observed=False).reset_index()
    ho = h.groupby(['user_id', 'date'])[['tiquetes', 'con_apostador', 'reimpresos']].sum().reset_index()
    e = leer('eliminados')
    e['min_eliminar'] = e['minutos_hasta_eliminar'].fillna(0) * e['eliminados']
    e = e[['user_id', 'date', 'eliminados', 'de_otro', 'min_eliminar']]
    t = leer('totales').merge(leer('sorteos'), on='paises_horarios_id', how='left')
    t['m_cr'] = t['monto'].where(t['pais'] == 'Costa Rica', 0)
    t['m_nic'] = t['monto'].where(t['pais'] == 'Nicaragua', 0)
    t['m_otro'] = t['monto'] - t['m_cr'] - t['m_nic']
    t['m_otros_prod'] = t['monto'].where(t['tipo'] != 'tiquetes', 0)
    t['m_manana'] = t['monto'].where(t['horario'] == 'Mañana', 0)
    t['m_mediodia'] = t['monto'].where(t['horario'] == 'Medio Día', 0)
    t['m_noche'] = t['monto'].where(t['horario'] == 'Noche', 0)
    pr = t.groupby(['user_id', 'date']).agg(m_cr=('m_cr', 'sum'), m_nic=('m_nic', 'sum'), m_otro=('m_otro', 'sum'), m_reventado=('reventado', 'sum'),
                                            m_otros_prod=('m_otros_prod', 'sum'), n_sorteos=('paises_horarios_id', 'nunique'),
                                            m_manana=('m_manana', 'sum'), m_mediodia=('m_mediodia', 'sum'), m_noche=('m_noche', 'sum')).reset_index()
    # El libro se conoce desde que se registró (created_at), no desde su fecha contable.
    lb = pd.read_parquet(f'{BASE}libro_deudas.parquet')
    lb['conocido'] = pd.to_datetime(lb['created_at']).dt.normalize()
    lb = lb.sort_values(['conocido', 'id']).groupby(['user_id', 'conocido'])['saldo_nuevo'].last().reset_index()
    lb.columns = ['user_id', 'date', 'libro']

    fin = c['date'].max()
    d = c[['user_id', 'date', 'ventas', 'premios', 'comision', 'utilidad', 'saldo', 'envio_premios']]
    for extra in (pagos, env, hf, ho, e, pr, lb):
        d = d.merge(extra, on=['user_id', 'date'], how='outer')
    series = {}
    for u, g in d.groupby('user_id'):
        g = g.set_index('date').sort_index()
        g = g[g.index <= fin]
        if g.empty:
            continue
        idx = pd.date_range(g.index.min(), fin)
        g = g.reindex(idx)
        g[['saldo', 'libro']] = g[['saldo', 'libro']].ffill()
        g = g[COLUMNAS].astype(float).fillna(0)
        series[u] = (idx, {col: g[col].values for col in COLUMNAS})
    return series


def tabla_ids():
    t = pd.read_excel('datos/externos/ids2023/ids_2023.xlsx', sheet_name='Tabla 21', header=None).iloc[9:, 1:9]
    t.columns = ['canton', 'I_salud', 'I_participacion', 'I_seguridad', 'I_educacion', 'I_economico', 'x', 'I_ids']
    t = t.dropna(subset=['canton'])
    t['clave'] = t['canton'].map(norm)
    z = pd.read_parquet(f'{BASE}zona.parquet')
    z['clave'] = z['zona'].map(norm).replace({'filadelfia': 'carrillo', 'tamarindo': 'santa cruz'})
    z = z.merge(t, on='clave', how='left')
    cols = ['I_ids', 'I_salud', 'I_participacion', 'I_seguridad', 'I_educacion', 'I_economico']
    z[cols] = z[cols].astype(float)
    return z.set_index('user_id')[cols]


def _pendiente(y):
    n = len(y)
    if n < 2:
        return np.nan
    x = np.arange(n) - (n - 1) / 2
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def _entropia(p):
    p = np.asarray(p, dtype=float)
    s = p.sum()
    if s <= 0:
        return np.nan
    p = p[p > 0] / s
    return float(-(p * np.log(p)).sum())


def _razon(a, b):
    return float(a) / float(b) if b else np.nan


def _pausas(activos):
    idx = np.flatnonzero(activos)
    if len(idx) == 0:
        return len(activos), len(activos), np.nan
    huecos = np.diff(idx) - 1
    return len(activos) - 1 - idx[-1], (huecos.max() if len(huecos) else 0), (huecos.mean() if len(huecos) else 0)


def calcular(series_usuario, fecha_inicio, corte, dias_ventana, con_catch22=True):
    """Variables de un vendedor. La ventana termina el día anterior a `corte`."""
    fechas, s = series_usuario
    i1 = int(np.searchsorted(fechas.values, np.datetime64(corte)))
    i0 = max(i1 - dias_ventana, int(np.searchsorted(fechas.values, np.datetime64(fecha_inicio))))
    ib = int(np.searchsorted(fechas.values, np.datetime64(fecha_inicio)))
    w = {k: v[i0:i1] for k, v in s.items()}
    previo = {k: v[ib:i0] for k, v in s.items()}
    n = i1 - i0
    v = w['ventas']
    act = v > 0
    V, U = v.sum(), w['utilidad'].sum()
    tick = w['tiquetes'].sum()
    r = {}

    # N: cuánto, sin mirar el orden de los días
    r['N_log_venta'] = np.log1p(V)
    r['N_dias_venta_pct'] = act.mean() if n else np.nan
    r['N_log_venta_dia_activo'] = np.log1p(v[act].mean()) if act.any() else np.nan
    r['N_log_tiquetes'] = np.log1p(tick)
    r['N_log_tiquete_medio'] = np.log1p(_razon(V, tick)) if tick else np.nan
    r['N_premios_venta'] = _razon(w['premios'].sum(), V)
    r['N_tasa_comision'] = np.median(w['comision'][act] / v[act]) if act.any() else np.nan
    r['N_margen'] = _razon(U, V)
    r['N_log_max_dia'] = np.log1p(v.max()) if n else np.nan

    # D: el orden sí importa
    rec, pmax, pmed = _pausas(act)
    r['D_dias_desde_venta'] = rec
    r['D_pausa_max'] = pmax
    r['D_pausa_media'] = pmed
    lv = np.log1p(v)
    r['D_pendiente_dia'] = _pendiente(lv)
    r['D_pendiente_actividad'] = _pendiente(act.astype(float))
    sem = np.array([v[max(0, n - 7 * (k + 1)):n - 7 * k].sum() for k in range(n // 7)])[::-1]
    r['D_pendiente_semana'] = _pendiente(np.log1p(sem)) if len(sem) >= 3 else np.nan
    r['D_cv_semana'] = sem.std() / (sem.mean() + 1) if len(sem) >= 2 else np.nan
    r['D_cv_dia'] = v[act].std() / (v[act].mean() + 1) if act.sum() > 1 else np.nan
    mitad = n // 2
    r['D_cambio_mitad'] = np.log1p(v[mitad:].sum()) - np.log1p(v[:mitad].sum())
    r['D_ultimos7_pct'] = _razon(v[-7:].sum(), V)
    r['D_pico_pct'] = _razon(v.max(), V) if n else np.nan
    r['D_dias_desde_pico'] = n - 1 - int(np.argmax(v)) if V > 0 else np.nan
    pv = previo['ventas']
    tiene_previo = len(pv) >= 7
    r['D_vs_historia'] = np.log1p(v.mean()) - np.log1p(pv.mean()) if tiene_previo and n else np.nan
    r['D_actividad_vs_historia'] = act.mean() - (pv > 0).mean() if tiene_previo and n else np.nan
    r['D_premio_racha'] = _pendiente(np.log1p(w['premios'])) if n else np.nan

    # M: lo que debe y lo que entrega
    pago, sal = w['pago_real'], w['saldo']
    r['M_saldo_rel'] = sal[-1] / (V + 1) if n else np.nan
    r['M_saldo_max_rel'] = sal.max() / (V + 1) if n else np.nan
    r['M_saldo_medio_rel'] = sal.mean() / (V + 1) if n else np.nan
    r['M_dias_saldo_pos'] = (sal > 0).mean() if n else np.nan
    r['M_pendiente_saldo_rel'] = _pendiente(sal) / (V / max(n, 1) + 1) if n else np.nan
    r['M_pago_rel'] = pago.sum() / (V + 1)
    r['M_cobertura'] = pago.sum() / (np.clip(w['utilidad'], 0, None).sum() + 1)
    r['M_log_n_pagos'] = np.log1p(w['n_pagos'].sum())
    rp, pgmax, pgmed = _pausas(pago > 0)
    r['M_dias_desde_pago'] = rp
    r['M_nunca_pago'] = float(not (pago > 0).any())
    r['M_intervalo_pago_max'] = pgmax
    r['M_intervalo_pago_medio'] = pgmed
    r['M_envio_premios_rel'] = w['envio_premios'].sum() / (V + 1)
    r['M_prestamo_rel'] = w['prestamo'].sum() / (V + 1)
    r['M_dias_prestamo'] = (w['prestamo'] > 0).mean() if n else np.nan
    r['M_libro_rel'] = max(w['libro'][-1], 0) / (V + 1) if n else np.nan
    r['M_tuvo_deuda_antes'] = float((s['libro'][ib:i1] > 0).any()) if i1 > ib else 0.0
    r['M_utilidad_neg_dias'] = (w['utilidad'] < 0).mean() if n else np.nan

    # P: qué y cuándo vende
    paises = np.array([w['m_cr'].sum(), w['m_nic'].sum(), w['m_otro'].sum()])
    tp = paises.sum()
    franjas = np.array([w['m_manana'].sum(), w['m_mediodia'].sum(), w['m_noche'].sum()])
    horas = np.array([w['h_temprano'].sum(), w['h_medio'].sum(), w['h_tarde'].sum()])
    r['P_cr_pct'], r['P_nic_pct'], r['P_otro_pais_pct'] = paises / tp if tp else (np.nan,) * 3
    r['P_reventado_rel'] = _razon(w['m_reventado'].sum(), tp)
    r['P_otros_productos_rel'] = _razon(w['m_otros_prod'].sum(), tp)
    r['P_sorteos_por_dia'] = w['n_sorteos'][act].mean() if act.any() else np.nan
    r['P_entropia_pais'] = _entropia(paises)
    f = franjas.sum()
    r['P_manana_pct'], r['P_mediodia_pct'], r['P_noche_pct'] = franjas / f if f else (np.nan,) * 3
    r['P_entropia_franja'] = _entropia(franjas)
    h = horas.sum()
    r['P_h_temprano_pct'], r['P_h_medio_pct'], r['P_h_tarde_pct'] = horas / h if h else (np.nan,) * 3
    r['P_entropia_hora'] = _entropia(horas)
    a, b = np.array([w[c][:mitad].sum() for c in ('m_cr', 'm_nic', 'm_otro')]), np.array([w[c][mitad:].sum() for c in ('m_cr', 'm_nic', 'm_otro')])
    r['P_cambio_mezcla'] = .5 * np.abs(a / a.sum() - b / b.sum()).sum() if a.sum() and b.sum() else np.nan

    # L: operación del vendedor
    el = w['eliminados'].sum()
    r['L_eliminados_rel'] = el / (tick + el + 1)
    r['L_dias_con_eliminados'] = (w['eliminados'] > 0).mean() if n else np.nan
    r['L_de_otro_rel'] = w['de_otro'].sum() / (el + 1)
    r['L_log_min_eliminar'] = np.log1p(w['min_eliminar'].sum() / el) if el else np.nan
    r['L_reimpresos_rel'] = w['reimpresos'].sum() / (tick + 1)
    r['L_apostador_rel'] = w['con_apostador'].sum() / (tick + 1)

    # T: catch22
    if con_catch22:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for nombre, serie in (('venta', lv), ('saldo', sal), ('pago', np.log1p(pago))):
                if n >= 10 and np.ptp(serie) > 0:
                    salida = pycatch22.catch22_all(serie.tolist())
                    r.update({f'T_{nombre}_{k}': x for k, x in zip(salida['names'], salida['values'])})
    return r


def contexto(fecha_inicio, corte, primer_tramo):
    corte = pd.Timestamp(corte)
    return {'C_antiguedad': (corte - pd.Timestamp(fecha_inicio)).days, 'C_primer_tramo': float(primer_tramo),
            'C_mes_sen': np.sin(2 * np.pi * corte.month / 12), 'C_mes_cos': np.cos(2 * np.pi * corte.month / 12)}


def test_sin_futuro(series, filas, rng=None, con_catch22=True):
    """Altera todo lo posterior al corte. Si alguna variable cambia, está mirando el futuro."""
    rng = rng or np.random.default_rng(0)
    revisadas = 0
    for user_id, inicio, corte, dias in filas:
        fechas, s = series[user_id]
        i1 = int(np.searchsorted(fechas.values, np.datetime64(corte)))
        a = calcular((fechas, s), inicio, corte, dias, con_catch22)
        alterado = {k: v.copy() for k, v in s.items()}
        for k in alterado:
            alterado[k][i1:] = rng.normal(5e5, 1e5, len(alterado[k]) - i1)
        b = calcular((fechas, alterado), inicio, corte, dias, con_catch22)
        assert a.keys() == b.keys(), (user_id, corte)
        for k in a:
            iguales = (np.isnan(a[k]) and np.isnan(b[k])) or a[k] == b[k]
            assert iguales, f'{k} mira el futuro: {a[k]} contra {b[k]} (vendedor {user_id}, corte {corte})'
        revisadas += 1
    return revisadas
