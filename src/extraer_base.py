"""Extrae de celeste_ml la base diaria por vendedor que usa el Paso 5.

Solo lee la base (usuario ml_lector) y guarda parquet en datos/intermedios/base/.
Correr desde la raíz del proyecto: .venv/Scripts/python.exe src/extraer_base.py
"""
import time
from pathlib import Path

import pandas as pd

from db import q

SALIDA = Path('datos/intermedios/base')
SALIDA.mkdir(parents=True, exist_ok=True)
VENDEDOR = "JOIN users u ON u.id = t.user_id AND u.es_test = 0 AND u.type = 'Vendedor'"


def guardar(nombre, sql_o_df):
    ini = time.time()
    df = q(sql_o_df) if isinstance(sql_o_df, str) else sql_o_df
    df.to_parquet(SALIDA / f'{nombre}.parquet', index=False)
    print(f'{nombre}: {len(df):,} filas en {time.time() - ini:.0f}s', flush=True)
    return df


guardar('cierre', f"""
    SELECT t.user_id, t.date, t.ventas, t.premios, t.comision, t.utilidad, t.saldo_anterior,
           t.deposito, t.envio_premios, t.envio_cierre, t.pago, t.saldo
    FROM vendedores_cierre_caja t {VENDEDOR}""")

guardar('pagos', f"""
    SELECT t.user_id, DATE(t.date) AS date, t.metodo_pago, COUNT(*) AS n, SUM(t.monto) AS monto
    FROM vendedores_pagos t {VENDEDOR} GROUP BY 1, 2, 3""")

guardar('envios', f"""
    SELECT t.user_id, DATE(t.date) AS date, t.tipo, t.procedencia_dinero, COUNT(*) AS n, SUM(t.monto) AS monto
    FROM vendedores_envios_dinero t {VENDEDOR} GROUP BY 1, 2, 3, 4""")

guardar('libro_deudas', f"""
    SELECT t.id, t.user_id, t.date, t.tipo, t.monto, t.saldo_viejo, t.saldo_nuevo, t.created_at
    FROM vendedores_deudas t {VENDEDOR} WHERE t.deleted_at IS NULL AND t.date >= '2021-10-29'""")

horas = []
for tabla in ('archivar_tiquetes', 'tiquetes'):
    horas.append(guardar(f'horas_{tabla}', f"""
        SELECT t.user_id, DATE(t.created_at) AS date, HOUR(t.created_at) AS hora, COUNT(*) AS tiquetes,
               SUM(t.apostador_id IS NOT NULL) AS con_apostador, SUM(t.reimprimir > 0) AS reimpresos
        FROM {tabla} t {VENDEDOR} GROUP BY 1, 2, 3"""))
guardar('horas', pd.concat(horas, ignore_index=True))
for tabla in ('archivar_tiquetes', 'tiquetes'):
    (SALIDA / f'horas_{tabla}.parquet').unlink()

guardar('eliminados', f"""
    SELECT t.user_id, DATE(t.created_at) AS date, COUNT(*) AS eliminados,
           SUM(t.deleted_by = t.user_id) AS propios, SUM(t.deleted_by <> t.user_id) AS de_otro,
           AVG(TIMESTAMPDIFF(MINUTE, t.created_at, t.updated_at)) AS minutos_hasta_eliminar
    FROM eliminar_tiquetes t {VENDEDOR} WHERE t.created_at >= '2021-10-29' GROUP BY 1, 2""")

totales = []
for tabla, orden in (('archivar_tiquetes_totales', 0), ('tiquetes_totales', 1)):
    d = q(f"""SELECT t.user_id, DATE(t.sorteo_date) AS date, t.tipo, t.paises_horarios_id,
                     SUM(t.monto) AS monto, SUM(t.reventado_monto) AS reventado, SUM(t.premio_total + t.reventado_premio_total) AS premio
              FROM {tabla} t {VENDEDOR} GROUP BY 1, 2, 3, 4""")
    d['orden'] = orden
    totales.append(d)
    print(f'{tabla}: {len(d):,}', flush=True)
tot = pd.concat(totales, ignore_index=True).sort_values('orden')
tot = tot.drop_duplicates(['user_id', 'date', 'tipo', 'paises_horarios_id'], keep='last').drop(columns='orden')
guardar('totales', tot)

guardar('sorteos', """
    SELECT ph.id AS paises_horarios_id, p.pais, ph.horario, ph.hora_cierre
    FROM paises_horarios ph JOIN paises p ON p.id = ph.pais_id""")
guardar('zona', "SELECT id AS user_id, zona FROM users WHERE type = 'Vendedor' AND es_test = 0")
print('listo', flush=True)
