"""Arma el paquete de datos para correr el proyecto sin la base.

Lleva las tablas que dejan los pasos 1 a 6 (datos/) y los resultados que git no guarda
(los .csv y .parquet de resultados/). No lleva nombres ni datos de contacto: solo
números de vendedor, fechas, montos en la escala de la copia y el cantón.

    python src/empaquetar_datos.py
"""
import zipfile
from datetime import date
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / f'paquete_datos_{date.today():%Y%m%d}.zip'
PROHIBIDO = ('name', 'email', 'telefono', 'store_name')


def incluir(ruta):
    if ruta.suffix not in ('.parquet', '.csv', '.json', '.xlsx'):
        return False
    rel = ruta.relative_to(RAIZ).as_posix()
    return rel.startswith('datos/') or (rel.startswith('resultados/') and ruta.suffix in ('.parquet', '.csv'))


def revisar_columnas(ruta):
    if ruta.suffix != '.parquet':
        return
    import pyarrow.parquet as pq
    cols = {c.lower() for c in pq.read_schema(ruta).names}
    malas = cols & set(PROHIBIDO)
    assert not malas, f'{ruta} trae columnas personales: {malas}'


archivos = sorted(r for r in RAIZ.rglob('*') if r.is_file() and '.venv' not in r.parts and incluir(r))
for r in archivos:
    revisar_columnas(r)
with zipfile.ZipFile(SALIDA, 'w', zipfile.ZIP_DEFLATED) as z:
    for r in archivos:
        z.write(r, r.relative_to(RAIZ).as_posix())
print(f'{len(archivos)} archivos en {SALIDA.name} ({SALIDA.stat().st_size / 1e6:.1f} MB). Se descomprime en la raíz del proyecto.')
