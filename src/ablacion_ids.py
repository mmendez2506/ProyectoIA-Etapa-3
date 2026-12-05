"""Ablación del índice de desarrollo social (grupo I) en el estudio de vendedores nuevos.

Mide cuánto aporta el grupo I al modelo final (promedio de rangos de logística y CatBoost) quitándolo.
SOLO usa fotos de desarrollo (t0 < 2025); nunca toca la prueba final.
Uso (desde la raíz del repo):  python src/ablacion_ids.py
Salida: resultados/diagnostico/ablacion_ids.json
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from diagnostico_modelo import SEMILLAS, puntuar_par  # noqa: E402
from validacion import boot_dif, cargar, columnas, desarrollo, particiones  # noqa: E402

warnings.filterwarnings('ignore')
SAL = Path('resultados/diagnostico')


def oof(d, grupos):
    cols = columnas(d, grupos)
    partes = []
    for bloque, tr, te in particiones(d):
        cs = [c for c in cols if tr[c].notna().any() and tr[c].nunique(dropna=True) > 1]
        p = puntuar_par('conjunto', tr, te, cs, 0, n_semillas_cb=len(SEMILLAS))[1]
        x = te[['user_id', 't', 't0', 'y']].copy()
        x['score'], x['bloque'] = p, bloque
        partes.append(x)
    return pd.concat(partes, ignore_index=True), len(cols)


def auc_bloques(o):
    return {b: round(roc_auc_score(g['y'], g['score']), 4) for b, g in o.groupby('bloque')}


if __name__ == '__main__':
    d = desarrollo(cargar('datos/intermedios/variables_nuevos_K14.parquet'))
    con, n_con = oof(d, ['I', 'N', 'D', 'M', 'P'])
    sin, n_sin = oof(d, ['N', 'D', 'M', 'P'])
    a_con, a_sin = auc_bloques(con), auc_bloques(sin)
    dif, lo, hi = boot_dif(con, sin)   # AUC(sin I) - AUC(con I)
    out = dict(variables_con_I=n_con, variables_sin_I=n_sin, auc_por_bloque_con_I=a_con, auc_por_bloque_sin_I=a_sin,
               auc_medio_con_I=round(float(np.mean(list(a_con.values()))), 4), auc_medio_sin_I=round(float(np.mean(list(a_sin.values()))), 4),
               diferencia_sin_menos_con=round(float(dif), 4), ic95=[round(float(lo), 4), round(float(hi), 4)])
    json.dump(out, open(SAL / 'ablacion_ids.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))
