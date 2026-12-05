"""Qué variable es dinámica y cuál estática, según la Etapa 1.

La hipótesis de la Etapa 1 llama dinámicas a las variables que miden tendencia,
variabilidad, recencia o cambio respecto del comportamiento habitual del propio
vendedor, sobre las series de venta, transacciones, pagos y saldo (sección C.4).
Todo lo demás (contexto, índice social, totales, proporciones y tasas de la
ventana) es estático. La clasificación es por lo que mide cada variable, no por
el grupo donde quedó guardada, y se fijó antes de evaluar la hipótesis.
"""
import numpy as np

TIPO = {
    # tendencia
    'D_pendiente_dia': 'tendencia', 'D_pendiente_actividad': 'tendencia', 'D_pendiente_semana': 'tendencia',
    'D_cambio_mitad': 'tendencia', 'D_ultimos7_pct': 'tendencia', 'D_premio_racha': 'tendencia',
    'M_pendiente_saldo_rel': 'tendencia', 'P_cambio_mezcla': 'tendencia',
    # variabilidad
    'D_cv_semana': 'variabilidad', 'D_cv_dia': 'variabilidad', 'D_pico_pct': 'variabilidad',
    'D_pausa_max': 'variabilidad', 'D_pausa_media': 'variabilidad',
    'M_intervalo_pago_max': 'variabilidad', 'M_intervalo_pago_medio': 'variabilidad',
    # recencia
    'D_dias_desde_venta': 'recencia', 'D_dias_desde_pico': 'recencia', 'M_dias_desde_pago': 'recencia',
    # cambio respecto del comportamiento habitual
    'D_vs_historia': 'cambio', 'D_actividad_vs_historia': 'cambio',
}


# Estado al cierre de la ventana (cuánto debe ese día): es una foto, no una tendencia.
# Depende del orden de los días solo porque toma el último valor.
FOTO = {'M_saldo_rel', 'M_libro_rel'}


def tipo(col):
    if col.startswith('T_'):
        return 'variabilidad'   # catch22 describe la forma de la serie: autocorrelación, rachas, dispersión
    return TIPO.get(col, 'estática')


def dividir(cols):
    est = [c for c in cols if tipo(c) == 'estática']
    din = [c for c in cols if tipo(c) != 'estática']
    return est, din


def comprobar_orden(series, filas, calcular):
    """Las variables estáticas de la ventana no deben cambiar si se desordenan los días.

    Si una variable marcada estática depende del orden, la clasificación está mal.
    """
    rng = np.random.default_rng(3)
    cambian = {}
    for user_id, inicio, corte, dias in filas:
        fechas, s = series[user_id]
        i1 = int(np.searchsorted(fechas.values, np.datetime64(corte)))
        i0 = max(i1 - dias, int(np.searchsorted(fechas.values, np.datetime64(inicio))))
        a = calcular((fechas, s), inicio, corte, dias, False)
        perm = rng.permutation(i1 - i0) + i0
        mezclado = {k: v.copy() for k, v in s.items()}
        for k in mezclado:
            mezclado[k][i0:i1] = s[k][perm]
        b = calcular((fechas, mezclado), inicio, corte, dias, False)
        for k in a:
            igual = (np.isnan(a[k]) and np.isnan(b[k])) or np.isclose(a[k], b[k], rtol=1e-9, atol=1e-12)
            cambian[k] = cambian.get(k, 0) + (not igual)
    return {k: v / len(filas) for k, v in cambian.items()}
