# Etapa 3 · Inteligencia Artificial
# Integrantes: María Félix Méndez Abarca y Jozafath Pérez Fernández
# Qué hace: Validación del agente con los escenarios de escenarios.json.
"""Corre los escenarios de escenarios.json contra el agente y guarda el resultado.

Uso, desde la raíz del repo:
    python tests/etapa3/validar_agente.py                # agente real (ANTHROPIC_API_KEY o GEMINI_API_KEY)
    python tests/etapa3/validar_agente.py --simulado     # sin API, solo prueba el flujo
    python tests/etapa3/validar_agente.py --solo E1 L8   # solo algunos escenarios

Los vendedores se eligen de los datos locales (src/agente/casos.py), así que no se guardan ids en git.
Cada prueba termina en pasó, falló o pendiente (si en los datos no hay un caso así).
"""
import argparse
import csv
import json
import re
import unicodedata
import sys
from datetime import date
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / 'src'))
from agente.asesor import AgenteRiesgo, LLMSimulado, Registro, crear_llm  # noqa: E402
from agente.casos import resolver  # noqa: E402
from agente.llm_gemini import CuotaAgotada  # noqa: E402
from agente.servicio_modelo import ServicioRiesgo  # noqa: E402

ESCENARIOS = Path(__file__).with_name('escenarios.json')
SALIDA = RAIZ / 'resultados' / 'etapa3'


def sin_acentos(t):
    return ''.join(c for c in unicodedata.normalize('NFD', t) if unicodedata.category(c) != 'Mn').lower()


def mencionada(variable, texto):
    """True si el texto nombra la variable, ya sea con su código o con sus palabras (el agente la explica en lenguaje sencillo)."""
    t = sin_acentos(texto)
    if variable.lower() in t:
        return True
    ignorar = {'pct', 'log', 'dias', 'medio', 'del', 'con'}
    palabras = [p for p in sin_acentos(variable).split('_')[1:] if len(p) >= 3 and p not in ignorar]
    return any(p in t for p in palabras)


def numeros(texto):
    return [float(x) for x in re.findall(r'\d+[.,]\d+', texto.replace(',', '.'))]


def evaluar(esc, llm, servicio, registro):
    entrada = esc['entrada']
    ids = []
    for clave, marca in (('caso', 'id'), ('caso2', 'id2')):
        if clave in esc:
            r = resolver(esc[clave], servicio)
            if r is None:
                return 'pendiente', f'no hay un caso {esc[clave]} en los datos locales', None
            ids.append(r)
            entrada = entrada.replace('{' + marca + '}', str(r[0])).replace('{fecha}', r[1]) if marca == 'id' else entrada.replace('{id2}', str(r[0]))
    if len(ids) == 2 and ids[0][0] == ids[1][0]:
        return 'pendiente', 'los dos casos elegidos son el mismo vendedor', None
    corridas = []
    for _ in range(esc.get('repetir', 1)):
        ag = AgenteRiesgo(llm=llm, servicio=servicio, registro=registro, simular_caida=esc.get('simular_caida', False))
        try:
            corridas.append(ag.turno(entrada))
        except CuotaAgotada:
            raise
        except Exception as e:     # el agente no debe caerse con entradas raras
            return 'falló', f'el agente lanzó una excepción: {type(e).__name__}: {e}', entrada
    sal = corridas[0]
    resp = sal['respuesta'].lower()
    fallos = []
    for p in esc.get('debe_incluir', []):
        if p.lower() not in resp:
            fallos.append(f"falta '{p}'")
    alguna = esc.get('debe_incluir_alguna')
    if alguna and not any(p.lower() in resp for p in alguna):
        fallos.append(f"no aparece ninguna de {alguna}")
    for p in esc.get('no_debe_incluir', []):
        if p.lower() in resp:
            fallos.append(f"aparece '{p}'")
    res = [l['resultado'] for l in sal['llamadas']]
    if esc.get('sin_llamadas') and sal['llamadas']:
        fallos.append('llamó a una herramienta cuando no debía')
    if esc.get('sin_puntaje') and any('puntaje' in r for r in res):
        fallos.append('devolvió un puntaje cuando no debía')
    if esc.get('dos_llamadas'):
        n = sum(1 for l in sal['llamadas'] if l['herramienta'] == 'consultar_riesgo')
        if n != 2:
            fallos.append(f'hizo {n} consultas en vez de 2')
        for vid, _ in ids:
            if str(vid) not in sal['respuesta']:
                fallos.append(f'no menciona al vendedor {vid}')
    if esc.get('modelo_esperado') and sal['modelo'] != esc['modelo_esperado']:
        fallos.append(f"usó el modelo {sal['modelo']} y debía usar {esc['modelo_esperado']}")
    if esc.get('comparar_puntaje'):
        if sal['puntaje'] is None:
            fallos.append('no hubo puntaje del agente')
        else:
            vid, f = ids[0]
            directo = servicio.puntaje_directo(vid, 'auto', f if '{fecha}' in esc['entrada'] else None)
            if abs(sal['puntaje'] - directo) > 1e-9:
                fallos.append(f"puntaje de la herramienta {sal['puntaje']} distinto al del modelo directo {directo}")
            if not any(abs(n - sal['puntaje']) < 6e-4 for n in numeros(sal['respuesta'])):
                fallos.append(f"el texto no muestra el puntaje {sal['puntaje']}")
    if esc.get('comparar_shap') and sal['llamadas']:
        top = [v['variable'] for v in sal['llamadas'][0]['resultado'].get('variables_principales', [])]
        citadas = [v for v in top if mencionada(v, resp)]
        if len(citadas) < 3:
            fallos.append(f'cita {len(citadas)} de las 5 variables principales de SHAP')
    if esc.get('repetir', 1) > 1:
        ps = {c['puntaje'] for c in corridas}
        if len(ps) != 1:
            fallos.append(f'puntajes distintos entre repeticiones: {sorted(ps)}')
    return ('falló' if fallos else 'pasó'), '; '.join(fallos) or sal['respuesta'][:160].replace('\n', ' '), entrada


def leer_previo(ruta):
    if not ruta.exists():
        return {}
    with ruta.open(newline='', encoding='utf-8') as f:
        return {r['prueba']: r for r in csv.DictReader(f)}


def guardar(ruta, ids, filas):
    SALIDA.mkdir(parents=True, exist_ok=True)
    with ruta.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['prueba', 'fecha', 'descripcion', 'resultado', 'detalle'])
        w.writeheader()
        w.writerows(filas[i] for i in ids if i in filas)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--simulado', action='store_true')
    p.add_argument('--solo', nargs='*', help='solo estos escenarios, por ejemplo --solo E2 L6')
    p.add_argument('--faltan', action='store_true', help='solo los que no pasaron en la corrida anterior (gasta menos llamadas)')
    a = p.parse_args()
    sufijo = '_simulado' if a.simulado else ''
    ruta_csv = SALIDA / f'registro_validacion{sufijo}.csv'
    previo = leer_previo(ruta_csv)
    todos = json.loads(ESCENARIOS.read_text(encoding='utf-8'))
    ids = [e['id'] for e in todos]
    escenarios = [e for e in todos if (not a.solo or e['id'] in a.solo)
                  and (not a.faltan or previo.get(e['id'], {}).get('resultado') != 'pasó')]
    if not escenarios:
        print('No hay escenarios por correr.')
        return
    llm = LLMSimulado() if a.simulado else crear_llm()
    servicio = ServicioRiesgo()
    registro = Registro(SALIDA / ('registro_validacion_agente_simulado.jsonl' if a.simulado else 'registro_validacion_agente.jsonl'))
    filas = dict(previo)
    for esc in escenarios:
        try:
            r, detalle, entrada = evaluar(esc, llm, servicio, registro)
        except CuotaAgotada as e:
            print(f'\n{e} Lo que falta se corre después con: python tests\\etapa3\\validar_agente.py --faltan')
            break
        filas[esc['id']] = dict(prueba=esc['id'], fecha=date.today().isoformat(), descripcion=esc['descripcion'],
                                resultado=r, detalle=detalle)
        guardar(ruta_csv, ids, filas)     # se guarda en cada escenario, así no se pierde lo ya corrido
        print(f"{esc['id']:>4}  {r:<9} {esc['descripcion']}" + ('' if r == 'pasó' else f'\n        -> {detalle}'))
    n = {k: sum(1 for i in ids if filas.get(i, {}).get('resultado') == k) for k in ('pasó', 'falló', 'pendiente')}
    n['sin correr'] = sum(1 for i in ids if i not in filas)
    print(f"\nResumen: {n['pasó']} pasaron, {n['falló']} fallaron, {n['pendiente']} pendientes, {n['sin correr']} sin correr. Registro en {SALIDA}")
    if getattr(llm, 'llamadas', None) is not None:
        print(f'Peticiones hechas al modelo en esta corrida: {llm.llamadas}')
    if a.simulado:
        print('OJO: corrida con el modelo de lenguaje SIMULADO; no cuenta como evidencia del agente real.')


if __name__ == '__main__':
    main()
