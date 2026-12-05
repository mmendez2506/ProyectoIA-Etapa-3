"""Prueba las 255 combinaciones de grupos con dos modelos en los dos estudios."""
import itertools
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from validacion import GRUPOS, cargar, columnas, desarrollo, evaluar, test_senalar_top

test_senalar_top()   # la selección del 20 % (recall_20 y precision_20) señala exactamente k aun con empates
SAL = Path('resultados/paso5')
SAL.mkdir(parents=True, exist_ok=True)
ESTUDIOS = {'principal': 'datos/intermedios/variables_principal_W4.parquet', 'nuevos': 'datos/intermedios/variables_nuevos_K14.parquet'}


def una(d, combo, tipo):
    cols = columnas(d, combo)
    m, _ = evaluar(d, cols, tipo)
    return dict(grupos='+'.join(combo), n_grupos=len(combo), n_variables=len(cols), modelo=tipo, **m)


for estudio, ruta in ESTUDIOS.items():
    ini = time.time()
    d = desarrollo(cargar(ruta))
    print(f'{estudio}: {len(d)} filas de desarrollo, {d.y.sum()} positivos, hasta {d.t0.max().date()}', flush=True)
    combos = [c for r in range(1, len(GRUPOS) + 1) for c in itertools.combinations(GRUPOS, r)]
    res = Parallel(n_jobs=14)(delayed(una)(d, c, t) for c in combos for t in ('lgb', 'logistica'))
    pd.DataFrame(res).sort_values('auc', ascending=False).to_csv(SAL / f'tamizaje_{estudio}.csv', index=False)
    print(f'  {len(res)} corridas en {time.time() - ini:.0f}s', flush=True)
print('listo', flush=True)
