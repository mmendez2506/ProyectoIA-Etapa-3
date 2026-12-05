# Agente asesor de riesgo

**Etapa 3 · Inteligencia Artificial.** **Integrantes:** María Félix Méndez Abarca y Jozafath Pérez Fernández.

El agente es un modelo de lenguaje que usa herramientas (tool calling) para consultar nuestro modelo de abandono con deuda y explicarle el resultado, con su SHAP, a alguien que no es técnico. Es la opción de agente asesor con explicación del enunciado.

## Cómo funciona

Se le pregunta algo como "¿qué riesgo tiene el vendedor 31?". El modelo de lenguaje llama a la herramienta `consultar_riesgo` con ese número. La herramienta busca la foto más reciente del vendedor en los datos de desarrollo, escoge el modelo (principal o nuevos) y devuelve el puntaje, si queda en el 20 % de mayor riesgo, las 5 variables que más pesan según SHAP y avisos de confiabilidad. Con eso el modelo de lenguaje arma la respuesta siguiendo las reglas del `SISTEMA` en `src/agente/asesor.py`. También tiene `info_modelo`, que da el desempeño y las limitaciones.

Cada mensaje, llamada y respuesta queda en `resultados/etapa3/registro_agente.jsonl`, una línea por evento. Ese archivo es la evidencia de las invocaciones.

## Archivos

- `src/agente/servicio_modelo.py`: entrena los modelos finales (o los carga de la caché) y calcula puntaje, SHAP y avisos.
- `src/agente/asesor.py`: el agente, con las reglas, las herramientas y el registro.
- `src/agente/casos.py`: escoge vendedores reales de los datos para las pruebas, sin guardar ids en git.
- `tests/etapa3/escenarios.json` y `tests/etapa3/validar_agente.py`: los escenarios de validación y el script que los corre.

## Cómo se corre

Desde la raíz del repo, con el entorno virtual activo:

```powershell
$env:GEMINI_API_KEY = "la-clave"   # o ANTHROPIC_API_KEY si se usa Claude
python src\agente\asesor.py
python src\agente\asesor.py --una "¿Qué riesgo tiene el vendedor 31?"
python tests\etapa3\validar_agente.py
```

La primera vez tarda unos minutos porque entrena los modelos y deja una caché en `datos/intermedios/`. El modelo de lenguaje puede ser Gemini (capa gratuita, `GEMINI_API_KEY`) o Claude (`ANTHROPIC_API_KEY`); con `AGENTE_PROVEEDOR` se elige cuál y con `AGENTE_MODELO` el nombre del modelo. Con `--simulado` todo corre sin API, usando reglas y plantillas en vez de un modelo de lenguaje; sirve para probar el flujo pero no es un agente real, así que no lo usamos como evidencia.

## Qué cuidamos

- Solo se consultan fotos anteriores a 2025, la prueba final no se toca. La etiqueta (`y`, `deuda`, `cese`, `fin_h`) nunca sale en la respuesta y hay una aserción que lo verifica.
- Al modelo de lenguaje solo le llegan el número del vendedor, el puntaje, el nivel de cada variable (bajo, medio o alto) y su aporte SHAP. No ve valores crudos ni nombres.
- El percentil y el "señalado" se calculan con predicciones fuera de muestra (GroupKFold por vendedor).
- Si algo falla, la herramienta devuelve el error como dato y el agente lo explica sin inventar un puntaje.

## Límites

El puntaje no es la probabilidad de abandonar, solo ordena para priorizar revisión. En el grupo principal solo cerca de 1 de cada 8 señalados abandona de verdad. Para nuevos el SHAP es el promedio de la logística (exacto) y de CatBoost (TreeSHAP), una aproximación más rápida que la de la Etapa 2. Si la foto formó parte del entrenamiento el puntaje sale más optimista, y el agente lo avisa.
