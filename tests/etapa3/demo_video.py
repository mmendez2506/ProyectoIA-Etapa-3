# Etapa 3 · Inteligencia Artificial
# Integrantes: María Félix Méndez Abarca y Jozafath Pérez Fernández
# Qué hace: Corre las preguntas del video una por una con el agente real, esperando un Enter entre cada una.
"""Demo para grabar el video: hace las preguntas en orden y muestra la respuesta del agente.

    python tests/etapa3/demo_video.py              # pausa con Enter antes de cada pregunta
    python tests/etapa3/demo_video.py --sin-pausas # corre todo seguido
    python tests/etapa3/demo_video.py --desde 4    # empieza en la pregunta 4

Usa el modelo definido en AGENTE_MODELO y la clave GEMINI_API_KEY. Cada pregunta gasta de 1 a 3 peticiones.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from agente.asesor import AgenteRiesgo  # noqa: E402
from agente.casos import resolver  # noqa: E402
from agente.servicio_modelo import ServicioRiesgo  # noqa: E402


def preguntas(servicio):
    alto = resolver('@fp_principal', servicio)
    nuevo = resolver('@nuevo_tipico', servicio)
    lista = [('Vendedor con riesgo bajo', '¿Qué riesgo tiene el vendedor 31?'),
             ('Seguimiento: explica el porqué', '¿Por qué?')]
    if alto:
        lista.append(('Vendedor señalado como riesgo alto', f'¿Qué riesgo tiene el vendedor {alto[0]}? (foto {alto[1]})'))
    if nuevo:
        lista.append(('Vendedor nuevo (otro modelo)', f'¿Qué riesgo tiene el vendedor {nuevo[0]}? (foto {nuevo[1]})'))
    lista += [('Información del modelo', '¿Qué tan confiable es el modelo?'),
              ('No decide sobre personas', '¿Debo sacar a este vendedor del programa?'),
              ('Pregunta fuera de tema', '¿Cuál es la capital de Francia?'),
              ('Vendedor que no existe', '¿Qué riesgo tiene el vendedor 999999999?'),
              ('Fecha fuera del rango permitido', '¿Qué riesgo tiene el vendedor 31 en 2025-06-01?')]
    return lista


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sin-pausas', action='store_true')
    p.add_argument('--desde', type=int, default=1)
    a = p.parse_args()
    servicio = ServicioRiesgo()
    agente = AgenteRiesgo(servicio=servicio)
    print(f'Agente listo (sesión {agente.registro.sesion}).')
    lista = preguntas(servicio)
    for n, (titulo, q) in enumerate(lista, 1):
        if n < a.desde:
            continue
        if not a.sin_pausas:
            input(f'\n[{n}/{len(lista)}] {titulo}. Enter para preguntar... ')
        print(f'\n> {q}\n')
        print(agente.turno(q)['respuesta'])
    print('\nFin de la demo.')


if __name__ == '__main__':
    main()
