"""Corre el proyecto completo en orden y explica en español qué falta si algo falla.

Desde la raíz del proyecto, con el entorno activado:

    python src/correr_todo.py              # con la base local: todos los pasos
    python src/correr_todo.py --sin-base   # sin la base: desde el Paso 5, con el paquete de datos
    python src/correr_todo.py --rapido     # se salta los análisis que tardan más de 10 minutos
    python src/correr_todo.py --desde 05   # empieza en un paso (ver la lista con --lista)

La prueba final (src/prueba_final.py) NO se corre aquí: ya se corrió una vez y
volver a correrla para ajustar algo la invalida.
"""
import argparse
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
INTER = RAIZ / 'datos' / 'intermedios'
IDS = RAIZ / 'datos' / 'externos' / 'ids2023' / 'ids_2023.xlsx'

# (código, tipo, archivo, usa la base, minutos aproximados, qué necesita antes, qué deja)
PASOS = [
    ('01', 'notebook', '01_latencia_B.ipynb', True, 1, [], ['latencia.parquet']),
    ('02', 'notebook', '02_pausas_delta.ipynb', True, 1, [], ['tramos_30d.parquet']),
    ('03', 'notebook', '03_cupos_reciclados.ipynb', True, 4, [], ['tramos_principal.parquet', 'deuda_por_tramo.parquet']),
    ('04', 'notebook', '04_poblacion_etiqueta.ipynb', True, 2, ['tramos_principal.parquet', 'deuda_por_tramo.parquet'], ['panel_referencia.parquet']),
    ('04b', 'notebook', '04b_nuevos_primeros_dias.ipynb', True, 1, ['tramos_principal.parquet'], ['panel_nuevos.parquet']),
    ('04c', 'notebook', '04c_dinero_e_ids.ipynb', True, 2, ['panel_nuevos.parquet', 'IDS'], ['features_nuevos.parquet']),
    ('04d', 'notebook', '04d_tope_saldo.ipynb', True, 2, ['features_nuevos.parquet'], []),
    ('05a', 'script', 'extraer_base.py', True, 2, [], ['base/cierre.parquet']),
    ('05b', 'script', 'construir_paneles.py', False, 1, ['base/cierre.parquet', 'tramos_principal.parquet', 'IDS'], ['variables_principal_W4.parquet', 'variables_nuevos_K14.parquet']),
    ('05c', 'script', 'correr_tamizaje.py', False, 1, ['variables_principal_W4.parquet'], []),
    ('05d', 'script', 'analisis_paso5.py', False, 10, ['variables_principal_W4.parquet'], []),
    ('05', 'notebook', '05_variables.ipynb', False, 1, ['../../resultados/paso5/tamizaje_principal.csv', '../../resultados/paso5/sensibilidad_BH.csv'], []),
    ('06a', 'script', 'comparar_modelos.py', False, 40, ['variables_principal_W4.parquet'], []),
    ('06b', 'script', 'modelos_extra.py', False, 35, ['variables_principal_W4.parquet'], []),
    ('06', 'notebook', '06_modelos_y_baselines.ipynb', False, 1, ['../../resultados/paso6/modelos_principal.csv'], []),
    # Diagnóstico (sección 2.4): solo usa fotos de desarrollo (t0 < 2025), nunca la prueba final.
    # Lo que dejan está en resultados/, por eso las rutas suben desde datos/intermedios/.
    ('06c', 'script', 'diagnostico_modelo.py', False, 7, ['variables_principal_W4.parquet', 'variables_nuevos_K14.parquet'],
     ['../../resultados/diagnostico/resumen.json']),
    ('06d', 'script', 'ablacion_ids.py', False, 1, ['variables_nuevos_K14.parquet'], ['../../resultados/diagnostico/ablacion_ids.json']),
    # Explicabilidad (SHAP) de los dos modelos finales, también solo con desarrollo
    ('06e', 'script', 'explicabilidad.py', False, 3, ['variables_principal_W4.parquet', 'variables_nuevos_K14.parquet'],
     ['../../resultados/explicabilidad/resumen.json']),
    ('07', 'notebook', '07_prueba_final.ipynb', False, 1, ['../../resultados/prueba_final/resultados_principal.csv'], []),
]
LENTOS = {'05d', '06a', '06b'}
LECTORES = {'05', '06', '07'}   # solo leen resultados guardados: si faltan, se saltan
LIBRERIAS = ['pandas', 'numpy', 'sklearn', 'lightgbm', 'xgboost', 'catboost', 'shap', 'pycatch22', 'sqlalchemy', 'pymysql',
             'openpyxl', 'nbconvert', 'ipykernel', 'tabpfn', 'interpret']


def falla(mensaje):
    print(f'\n[ERROR] {mensaje}\n')
    sys.exit(1)


def revisar_entorno():
    if sys.version_info < (3, 11):
        falla(f'Se necesita Python 3.11 o más nuevo y este es {sys.version.split()[0]}. '
              'Instala Python 3.11 y crea el entorno con:  py -3.11 -m venv .venv')
    faltan = []
    for lib in LIBRERIAS:
        try:
            importlib.import_module(lib)
        except ImportError:
            faltan.append(lib)
    if faltan:
        falla(f'Faltan librerías: {", ".join(faltan)}. Con el entorno activado corre:  python -m pip install -r requirements.txt')
    print(f'[ok] Python {sys.version.split()[0]} y librerías instaladas')


def revisar_base():
    sys.path.insert(0, str(RAIZ / 'src'))
    try:
        from db import q
        n = int(q('SELECT COUNT(*) AS n FROM users').iloc[0]['n'])
    except Exception as e:
        texto = str(e).splitlines()[0][:200]
        pista = ('MariaDB no está encendida: abre WAMP o XAMPP.' if 'connect' in texto.lower() or '2003' in texto
                 else 'Falta el usuario de solo lectura. Créalo con root, como dice el README (sección "Base de datos").' if '1045' in texto or '1044' in texto or 'denied' in texto.lower()
                 else 'Falta importar la base celeste_ml (sección "Base de datos" del README).' if '1049' in texto or 'unknown database' in texto.lower()
                 else 'Revisa la sección "Base de datos" del README.')
        falla(f'No se pudo leer la base celeste_ml con el usuario ml_lector.\n        {pista}\n        Detalle: {texto}')
    print(f'[ok] Base celeste_ml disponible ({n} usuarios)')


def necesita(lista):
    faltan = []
    for x in lista:
        ruta = IDS if x == 'IDS' else INTER / x
        if not ruta.exists():
            faltan.append('el Excel del IDS en datos/externos/ids2023/ids_2023.xlsx' if x == 'IDS' else (INTER / x).resolve().relative_to(RAIZ).as_posix())
    return faltan


def correr(paso):
    codigo, tipo, archivo, _, minutos, _, deja = paso
    entorno = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONPATH': str(RAIZ / 'src')}
    if tipo == 'notebook':
        cmd = [sys.executable, '-m', 'nbconvert', '--to', 'notebook', '--execute', '--inplace',
               '--ExecutePreprocessor.timeout=3600', archivo]
        carpeta = RAIZ / 'notebooks'
    else:
        cmd = [sys.executable, '-u', str(RAIZ / 'src' / archivo)]
        carpeta = RAIZ
    registro = RAIZ / 'resultados' / 'registros' / f'{codigo}_{Path(archivo).stem}.txt'
    registro.parent.mkdir(parents=True, exist_ok=True)
    print(f'--> Paso {codigo}: {archivo} (unos {minutos} min)...', flush=True)
    ini = time.time()
    with open(registro, 'w', encoding='utf-8') as f:
        r = subprocess.run(cmd, cwd=carpeta, env=entorno, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        cola = registro.read_text(encoding='utf-8', errors='replace').splitlines()[-25:]
        falla(f'El paso {codigo} ({archivo}) falló. Últimas líneas del registro {registro.relative_to(RAIZ)}:\n' + '\n'.join(cola))
    faltan = [d for d in deja if not (INTER / d).exists()]
    if faltan:
        falla(f'El paso {codigo} terminó pero no dejó {", ".join(faltan)}.')
    print(f'    listo en {time.time() - ini:.0f}s', flush=True)


def main():
    p = argparse.ArgumentParser(description='Corre el proyecto en orden.')
    p.add_argument('--sin-base', action='store_true', help='usar el paquete de datos y saltar los pasos que leen la base')
    p.add_argument('--rapido', action='store_true', help='saltar los análisis que tardan más de 10 minutos')
    p.add_argument('--desde', help='código del paso para empezar, por ejemplo 05')
    p.add_argument('--solo', help='correr un solo paso, por ejemplo 04')
    p.add_argument('--lista', action='store_true', help='mostrar los pasos y salir')
    a = p.parse_args()

    if a.lista:
        for c, t, f, base, m, _, _ in PASOS:
            print(f'{c:4s} {t:9s} {f:32s} {"usa la base" if base else "":12s} ~{m} min')
        return
    os.chdir(RAIZ)
    revisar_entorno()
    pasos = PASOS
    if a.solo:
        pasos = [x for x in PASOS if x[0] == a.solo] or falla(f'No existe el paso {a.solo}. Usa --lista.')
    elif a.desde:
        codigos = [x[0] for x in PASOS]
        if a.desde not in codigos:
            falla(f'No existe el paso {a.desde}. Usa --lista.')
        pasos = PASOS[codigos.index(a.desde):]
    if a.sin_base:
        saltados = [x[0] for x in pasos if x[3]]
        pasos = [x for x in pasos if not x[3]]
        if saltados:
            print(f'[sin base] se saltan los pasos {", ".join(saltados)}; sus resultados vienen en el paquete de datos')
    if a.rapido:
        pasos = [x for x in pasos if x[0] not in LENTOS]
        print(f'[rápido] se saltan {", ".join(sorted(LENTOS))}; los notebooks 05 y 06 usan los resultados ya guardados')
    if any(x[3] for x in pasos):
        revisar_base()
    for paso in pasos:
        faltan = necesita(paso[5])
        if faltan and paso[0] in LECTORES:
            print(f'--> Paso {paso[0]}: se salta porque faltan {", ".join(faltan)} (vienen en el paquete de datos)')
            continue
        if faltan:
            sugerencia = ('Descomprime el paquete de datos en la raíz del proyecto.' if a.sin_base
                          else 'Corre antes los pasos anteriores (sin --desde) o usa el paquete de datos.')
            falla(f'El paso {paso[0]} necesita {", ".join(faltan)}. {sugerencia}')
        correr(paso)
    print('\nTodo listo. Los resultados están en notebooks/ y resultados/. La prueba final no se volvió a correr, a propósito.')


if __name__ == '__main__':
    main()
