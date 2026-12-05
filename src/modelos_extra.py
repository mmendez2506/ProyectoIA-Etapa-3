"""Paso 6b: modelos que faltaban, con la misma validación de 2023-2024.

TabPFN v2 (Hollmann et al. [11]) queda solo como comparación adicional, como dice la
Etapa 1, mientras el docente no lo apruebe. Los demás pueden elegirse como modelo final.

Regla de elección, escrita antes de correr esto:
  en cada estudio gana el modelo con mayor AUC medio, sobre el conjunto simple o el
  mejor del Paso 5, siempre que supere a la logística del mismo conjunto con un
  intervalo de 95% que excluya el cero. Si ninguno lo logra, queda la logística sobre
  el conjunto que mejor le vaya.
"""
import json
import os
import time
import warnings

os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'   # TabPFN manda datos de uso a su empresa si no se apaga
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from tabpfn import TabPFNClassifier

from comparar_modelos import P5, RUTAS, metricas, oof_de, promedio_rangos
from validacion import boot_dif, cargar, columnas, desarrollo, modelo

warnings.filterwarnings('ignore')
torch.set_num_threads(8)
SAL = Path('resultados/paso6')


def escalado(est):
    return make_pipeline(SimpleImputer(strategy='median'), QuantileTransformer(n_quantiles=200, output_distribution='normal'), est)


FAB = {
    'logística regularizada': lambda s: modelo('logistica', s),
    'lightgbm': lambda s: modelo('lgb', s),
    'catboost': lambda s: CatBoostClassifier(iterations=500, depth=4, learning_rate=.03, l2_leaf_reg=5, auto_class_weights='Balanced',
                                             random_seed=s, verbose=0, thread_count=4),
    'EBM (explicable)': lambda s: ExplainableBoostingClassifier(interactions=5, max_bins=64, outer_bags=4, random_state=s, n_jobs=4),
    'hist gradient boosting': lambda s: HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=200, l2_regularization=5,
                                                                       class_weight='balanced', random_state=s),
    'red neuronal (MLP)': lambda s: escalado(MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True, max_iter=500, random_state=s)),
    'SVM': lambda s: escalado(SVC(C=.5, probability=True, class_weight='balanced', random_state=s)),
    'kNN': lambda s: escalado(KNeighborsClassifier(n_neighbors=75, weights='distance')),
    'naive bayes': lambda s: escalado(GaussianNB()),
    # Sin GPU, TabPFN pide confirmar que se acepta la lentitud con más de 1,000 filas
    'TabPFN v2 (comparación)': lambda s: TabPFNClassifier(device='cpu', random_state=s, ignore_pretraining_limits=True),
}
DETERMINISTAS = {'logística regularizada', 'kNN', 'naive bayes'}


def correr(d, cols, nombre):
    import comparar_modelos
    comparar_modelos.DETERMINISTAS = DETERMINISTAS | {'TabPFN v2 (comparación)'}
    return oof_de(d, cols, FAB[nombre], nombre)


if __name__ == '__main__':
    ini = time.time()
    resumen = {}
    for estudio, ruta in RUTAS.items():
        d = desarrollo(cargar(ruta))
        conjuntos = {'simple del Paso 5': columnas(d, P5[estudio]['simple']['grupos'].split('+')),
                     'mejor del Paso 5': columnas(d, P5[estudio]['mejor']['grupos'].split('+'))}
        livianos = [m for m in FAB if m != 'TabPFN v2 (comparación)']
        tareas = [(cn, mn) for cn in conjuntos for mn in livianos]
        oofs = dict(zip(tareas, Parallel(n_jobs=4)(delayed(correr)(d, conjuntos[cn], mn) for cn, mn in tareas)))
        print(f'{estudio}: modelos livianos listos, {time.time() - ini:.0f}s', flush=True)
        for cn in conjuntos:
            oofs[(cn, 'TabPFN v2 (comparación)')] = correr(d, conjuntos[cn], 'TabPFN v2 (comparación)')
            print(f'{estudio}: TabPFN {cn} listo, {time.time() - ini:.0f}s', flush=True)
            for otro in ('lightgbm', 'catboost', 'TabPFN v2 (comparación)', 'EBM (explicable)'):
                oofs[(cn, f'promedio logística + {otro}')] = promedio_rangos(oofs[(cn, 'logística regularizada')], oofs[(cn, otro)])
        filas, difs = [], []
        for (cn, mn), oof in oofs.items():
            filas.append(dict(conjunto=cn, modelo=mn, **{k: round(v, 4) for k, v in metricas(oof).items()}))
            if mn != 'logística regularizada':
                b, lo, hi = boot_dif(oofs[(cn, 'logística regularizada')], oof, 1000)
                difs.append(dict(conjunto=cn, modelo=mn, dif_vs_logistica=round(b, 4), ic_bajo=round(lo, 4), ic_alto=round(hi, 4)))
        tabla = pd.DataFrame(filas).merge(pd.DataFrame(difs), on=['conjunto', 'modelo'], how='left').sort_values('auc', ascending=False)
        tabla.to_csv(SAL / f'modelos_extra_{estudio}.csv', index=False)
        for k, oof in oofs.items():
            oof.assign(conjunto=k[0], modelo=k[1]).to_parquet(SAL / f'oof_extra_{estudio}_{abs(hash(k)) % 10**8}.parquet', index=False)
        print(tabla.to_string(index=False), flush=True)

        elegibles = tabla[~tabla['modelo'].str.contains('TabPFN') & (tabla['modelo'] != 'logística regularizada') & (tabla['ic_bajo'] > 0)]
        if len(elegibles):
            g = elegibles.iloc[0]
            eleccion = dict(conjunto=g['conjunto'], modelo=g['modelo'], auc=g['auc'], razon='supera a la logística con IC que excluye el cero')
        else:
            g = tabla[tabla['modelo'] == 'logística regularizada'].iloc[0]
            eleccion = dict(conjunto=g['conjunto'], modelo=g['modelo'], auc=g['auc'], razon='ningún modelo supera a la logística con IC que excluye el cero')
        resumen[estudio] = eleccion
        print(estudio, eleccion, flush=True)
    json.dump(resumen, open(SAL / 'eleccion_por_regla.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('LISTO', time.time() - ini, flush=True)
