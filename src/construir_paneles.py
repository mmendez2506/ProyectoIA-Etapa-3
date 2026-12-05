"""Construye las tablas de variables de los dos estudios.

Correr desde la raíz: .venv/Scripts/python.exe src/construir_paneles.py
Salen variables_principal_W*.parquet y variables_nuevos_K*.parquet en datos/intermedios/.
Incluyen 2025-2026 porque la prueba final las necesitará; el desarrollo las filtra.
"""
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from variables import cargar_series, calcular, contexto, tabla_ids, test_sin_futuro

SAL = 'datos/intermedios/'
DELTA = 30
FIN = None


def tramos_base():
    tr = pd.read_parquet(SAL + 'tramos_principal.parquet')
    oc = pd.read_parquet(SAL + 'deuda_por_tramo.parquet')
    tr = tr.merge(oc[['user_id', 't', 'r_i']], on=['user_id', 't'], how='left')
    tr['primer_tramo'] = tr.groupby('user_id')['t'].transform('min') == tr['t']
    return tr


def panel_principal(tr, series, W, B=6, H=16, K=5):
    meses = pd.date_range('2022-01-01', FIN, freq='MS')
    W_, B_, H_ = pd.Timedelta(weeks=W), pd.Timedelta(weeks=B), pd.Timedelta(weeks=H)
    d_ = pd.Timedelta(days=DELTA)
    filas = []
    for x in tr.itertuples():
        fechas, s = series[x.user_id]
        i_ini, i_fin = np.searchsorted(fechas.values, np.datetime64(x.inicio)), np.searchsorted(fechas.values, np.datetime64(x.fin))
        dias = fechas[i_ini:i_fin + 1][s['ventas'][i_ini:i_fin + 1] > 0]
        for t0 in meses:
            if t0 - B_ - W_ < x.inicio or (pd.notna(x.r_i) and t0 >= x.r_i):
                continue
            ant = dias[dias < t0]
            if len(ant) == 0 or t0 - ant[-1] >= d_:
                continue
            n_w = ((dias >= t0 - B_ - W_) & (dias < t0 - B_)).sum()
            if n_w < K:
                continue
            fin_h = t0 + H_
            if fin_h > FIN:
                continue
            ult = dias[dias <= fin_h][-1]
            deuda = pd.notna(x.r_i) and t0 < x.r_i <= fin_h
            filas.append(dict(user_id=x.user_id, t=x.t, inicio=x.inicio, primer_tramo=x.primer_tramo, t0=t0, corte=t0 - B_, r_i=x.r_i,
                              fin_h=fin_h, deuda=int(deuda), cese=int(fin_h - ult >= d_), y=int(deuda and fin_h - ult >= d_)))
    return pd.DataFrame(filas)


def panel_nuevos(tr, series, K, H=16):
    filas = []
    H_ = pd.Timedelta(weeks=H)
    for x in tr[tr['inicio'] >= '2022-01-01'].itertuples():
        corte = x.inicio + pd.Timedelta(days=K)
        if pd.notna(x.r_i) and x.r_i <= corte:
            continue
        fin_h = corte + H_
        if fin_h > FIN:
            continue
        fechas, s = series[x.user_id]
        i_ini, i_fin = np.searchsorted(fechas.values, np.datetime64(x.inicio)), np.searchsorted(fechas.values, np.datetime64(x.fin))
        dias = fechas[i_ini:i_fin + 1][s['ventas'][i_ini:i_fin + 1] > 0]
        ult = dias[dias <= fin_h][-1]
        deuda = pd.notna(x.r_i) and x.r_i <= fin_h
        filas.append(dict(user_id=x.user_id, t=x.t, inicio=x.inicio, primer_tramo=x.primer_tramo, t0=corte, corte=corte, r_i=x.r_i,
                          fin_h=fin_h, deuda=int(deuda), cese=int(fin_h - ult >= pd.Timedelta(days=DELTA)),
                          y=int(deuda), y_abandono=int(deuda and fin_h - ult >= pd.Timedelta(days=DELTA))))
    return pd.DataFrame(filas)


def agregar_variables(panel, series, ids, dias_ventana):
    def una(x):
        r = calcular(series[x.user_id], x.inicio, x.corte, dias_ventana)
        r.update(contexto(x.inicio, x.corte, x.primer_tramo))
        return r
    vars_ = Parallel(n_jobs=12, backend='threading', batch_size=50)(delayed(una)(x) for x in panel.itertuples())
    out = pd.concat([panel.reset_index(drop=True), pd.DataFrame(vars_)], axis=1)
    out = out.join(ids, on='user_id')
    out['I_sin_dato'] = out['I_ids'].isna().astype(float)
    return out


if __name__ == '__main__':
    ini = time.time()
    series = cargar_series()
    FIN = max(f[-1] for f, _ in series.values())
    print(f'series: {len(series)} vendedores, hasta {FIN.date()}, {time.time() - ini:.0f}s', flush=True)
    ids = tabla_ids()
    tr = tramos_base()
    tr = tr[tr['user_id'].isin(series)]

    rng = np.random.default_rng(11)
    for W in (4, 8, 12):
        p = panel_principal(tr, series, W)
        print(f'principal W={W}: {len(p)} filas, {p.y.sum()} y=1, {p[p.y == 1][["user_id", "t"]].drop_duplicates().shape[0]} vendedores y=1', flush=True)
        muestra = p.sample(min(400, len(p)), random_state=W)
        n = test_sin_futuro(series, [(x.user_id, x.inicio, x.corte, 7 * W) for x in muestra.itertuples()], rng)
        print(f'  sin futuro: {n} filas revisadas, ninguna variable cambió', flush=True)
        v = agregar_variables(p, series, ids, 7 * W)
        v.to_parquet(f'{SAL}variables_principal_W{W}.parquet', index=False)
        print(f'  {v.shape[1]} columnas, {time.time() - ini:.0f}s', flush=True)
    for K in (7, 14, 21):
        p = panel_nuevos(tr, series, K)
        print(f'nuevos K={K}: {len(p)} vendedores, y=1: {p.y.sum()}, abandono: {p.y_abandono.sum()}', flush=True)
        muestra = p.sample(min(400, len(p)), random_state=K)
        n = test_sin_futuro(series, [(x.user_id, x.inicio, x.corte, K) for x in muestra.itertuples()], rng, con_catch22=K >= 10)
        print(f'  sin futuro: {n} filas revisadas, ninguna variable cambió', flush=True)
        v = agregar_variables(p, series, ids, K)
        v.to_parquet(f'{SAL}variables_nuevos_K{K}.parquet', index=False)
        print(f'  {v.shape[1]} columnas, {time.time() - ini:.0f}s', flush=True)
    print('listo', flush=True)
