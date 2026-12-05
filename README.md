# Riesgo de abandono con deuda — Etapa 3

**Estudiantes:** María Félix Méndez Abarca y Jozafath Pérez Fernández  
**Curso:** Inteligencia Artificial — Instituto Tecnológico de Costa Rica

## Sobre el proyecto

El proyecto busca identificar qué vendedores podrían dejar de operar y mantener una deuda pendiente. Para hacerlo, trabajamos con modelos de aprendizaje automático sobre datos tabulares y utilizamos SHAP para entender qué variables influyen más en sus predicciones. La Etapa 2 construyó y evaluó los modelos; en esta tercera etapa agregamos un agente asesor que los consulta y explica el resultado (ver la sección siguiente).

El trabajo incluye dos análisis: uno considera a todos los vendedores y el otro se enfoca en quienes apenas están comenzando, utilizando la información disponible durante sus primeros días. La propuesta metodológica se describe con más detalle en el artículo de la Etapa 1.

Los datos utilizados pertenecen a la empresa y son privados, por lo que no se incluyen en el repositorio. Sin embargo, **los notebooks de la carpeta `notebooks/` pueden consultarse directamente en GitHub**, con sus tablas, gráficos y resultados, sin necesidad de ejecutar el proyecto.

## Etapa 3: agente asesor

El agente es un modelo de lenguaje con llamadas a herramientas. Una persona le pregunta por un vendedor en español, el agente consulta nuestro modelo de riesgo y explica el puntaje y las variables principales (SHAP) con palabras sencillas. El modelo de lenguaje no calcula nada: el puntaje y el SHAP salen del modelo de la Etapa 2.

El agente solo recibe el número del vendedor, el puntaje, el nivel relativo de cada variable y su aporte SHAP. No ve valores crudos ni la etiqueta, y solo consulta fotos anteriores a 2025. No decide sobre personas: ayuda a priorizar qué casos revisar.

**Archivos principales**

- `src/agente/servicio_modelo.py`: calcula el puntaje y el SHAP de un vendedor.
- `src/agente/asesor.py`: el agente, sus reglas, sus herramientas y el registro de cada consulta.
- `src/agente/llm_gemini.py`: conexión con Gemini. El agente también puede usar Claude (`crear_llm()` elige según la clave que haya).
- `src/agente/casos.py`: elige vendedores reales de los datos locales para las pruebas.
- `tests/etapa3/escenarios.json` y `tests/etapa3/validar_agente.py`: los 23 escenarios de validación y el script que los corre.
- `tests/etapa3/demo_video.py`: corre las preguntas de la demostración.
- `docs/etapa3/agente.md`, `docs/etapa3/validacion_agente.md` y `docs/etapa3/evidencia_agente.md`: descripción del agente, resultados de la validación y evidencia.

**Cómo ejecutarlo.** Necesita el paquete de datos de la Etapa 2 (ver más abajo) y una clave de API. Para Gemini, con el plan gratuito, la clave se saca en aistudio.google.com/apikey. La clave se pone solo en la terminal; no se guarda en ningún archivo del repositorio.

```powershell
$env:GEMINI_API_KEY = "su_clave"
$env:AGENTE_MODELO = "gemini-3.5-flash-lite"
.venv\Scripts\python.exe src\agente\asesor.py --una "¿Qué riesgo tiene el vendedor 31?"
```

Sin `--una` abre un chat. Con `--simulado` corre sin API, solo para probar el flujo; no usa un modelo de lenguaje y no cuenta como evidencia. Con `ANTHROPIC_API_KEY` usa Claude.

**Validación.** Los escenarios cubren casos normales, vendedores nuevos, límites, preguntas fuera de tema, instrucciones escondidas en los datos y fallas del servicio:

```powershell
.venv\Scripts\python.exe tests\etapa3\validar_agente.py
```

El plan gratuito de Gemini limita las peticiones por día y por modelo. Por eso el script guarda el avance después de cada escenario y se detiene con un aviso si se acaba la cuota; `--faltan` corre solo los que no han pasado. Los resultados quedan en `resultados/etapa3/`, que no se incluye en Git.

Con el plan gratuito, Google puede usar los datos enviados. Por eso al modelo de lenguaje solo le llegan el número del vendedor, el puntaje y niveles relativos.

## Cómo ejecutar el proyecto

Estas instrucciones están pensadas para Windows, tanto en PowerShell como en el Símbolo del sistema (cmd). Todos los comandos deben ejecutarse desde la carpeta principal del proyecto.

No es necesario activar manualmente el entorno virtual, ya que los comandos utilizan directamente `.venv\Scripts\python.exe`.

### 1. Preparar Python e instalar las librerías

Primero, necesitamos **Python 3.11**. Es importante utilizar esta versión porque algunas dependencias podrían presentar problemas de instalación con otras versiones. Si todavía no está instalado, se puede descargar desde [python.org](https://www.python.org/).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Este proceso solo se realiza una vez. Puede tardar varios minutos, principalmente por la descarga de PyTorch. Recomendamos ejecutar los comandos tal como aparecen, sin utilizar `Activate.ps1`, ya que en cmd puede abrirse el Bloc de notas en lugar de activar el entorno.

### 2. Elegir cómo trabajar con los datos

Hay dos maneras de ejecutar el proyecto, dependiendo de si se cuenta o no con la base de datos original.

#### Opción A: ejecutar sin la base de datos (recomendada para revisar los resultados)

Es la opción más sencilla para reproducir buena parte del análisis.

1. Solicitar el archivo `paquete_datos_AAAAMMDD.zip`, de aproximadamente 27 MB. Este archivo no se encuentra en Git.
2. Descomprimirlo en la carpeta principal del proyecto. Las carpetas `datos/` y `resultados/paso5/` deben quedar al mismo nivel que `src/`.
3. Ejecutar:

```powershell
.venv\Scripts\python.exe src\correr_todo.py --sin-base --rapido
```

Con este comando se vuelven a generar las variables y el tamizaje, se ejecutan el diagnóstico del modelo, el análisis de ablación del IDS y la explicabilidad, y se actualizan los notebooks 05, 06 y 07. El proceso tarda aproximadamente **13 minutos**.

Si se omite `--rapido`, también se ejecutan los análisis más extensos, por lo que el tiempo total puede aumentar a alrededor de una hora y media.

#### Opción B: ejecutar con la base de datos original

Esta alternativa permite realizar el procesamiento desde el inicio, pero requiere configurar MariaDB y contar con los archivos originales.

1. Instalar MariaDB mediante WAMP o XAMPP e iniciar el servicio.
2. Descomprimir con 7-Zip el respaldo `celeste_ml_AAAA-MM-DD.sql.gz`.
3. Desde el usuario `root`, crear la base de datos, importar el respaldo y configurar el usuario de solo lectura:

```powershell
mysql -u root -e "CREATE DATABASE celeste_ml CHARACTER SET utf8mb4"
```

```powershell
cmd /c "mysql -u root celeste_ml < celeste_ml_2026-10-23.sql"
```

```powershell
mysql -u root -e "CREATE USER 'ml_lector'@'localhost'; GRANT SELECT ON celeste_ml.* TO 'ml_lector'@'localhost'; CREATE USER 'ml_lector'@'127.0.0.1'; GRANT SELECT ON celeste_ml.* TO 'ml_lector'@'127.0.0.1'"
```

Si Windows no reconoce el comando `mysql`, hay que indicar la ruta completa del ejecutable. Por ejemplo: `C:\wamp64\bin\mariadb\mariadb11.5.2\bin\mysql.exe` o `C:\xampp\mysql\bin\mysql.exe`.

4. Colocar el Excel del Índice de Desarrollo Social en `datos/externos/ids2023/ids_2023.xlsx`. Este archivo se proporciona por separado.
5. Ejecutar:

```powershell
.venv\Scripts\python.exe src\correr_todo.py --rapido
```

### Opciones disponibles

El script permite ejecutar todo el flujo o seleccionar únicamente las partes que se necesiten. Para consultar los pasos y sus tiempos estimados:

```powershell
.venv\Scripts\python.exe src\correr_todo.py --lista
```

| Opción | Para qué sirve |
|---|---|
| `--lista` | Muestra los pasos disponibles, su orden y duración aproximada. |
| `--sin-base` | Omite los procesos que consultan la base de datos y utiliza el paquete preparado. |
| `--rapido` | Omite los análisis que tardan más de diez minutos. |
| `--desde 05` | Comienza la ejecución desde el paso indicado. |
| `--solo 04` | Ejecuta únicamente un paso. También se puede usar `--solo 06c` o `--solo 06d`. |

Si ocurre algún error, el programa indica qué hace falta y guarda el registro completo en `resultados/registros/`.

**Importante:** la prueba final (`src/prueba_final.py`) no debe volver a ejecutarse. Ya se realizó una vez, con el plan definido en el commit `6ee8219`. Repetirla para modificar o ajustar el modelo invalidaría esa evaluación.

### Ejecutar con Docker

También se puede utilizar Docker, sin instalar Python ni MariaDB directamente en Windows. Solo es necesario tener Docker Desktop abierto.

La primera vez, Docker construye la imagen y este proceso puede tardar unos diez minutos.

**Sin base de datos:** una vez descomprimido el paquete en la carpeta principal, ejecutar:

```powershell
docker compose run --rm proyecto python src/correr_todo.py --sin-base --rapido
```

**Con base de datos:** copiar el respaldo `celeste_ml_*.sql.gz` a `docker/respaldo/` y levantar el servicio:

```powershell
docker compose --profile base up -d db
```

Para revisar el avance de la importación:

```powershell
docker compose logs -f db
```

La primera importación se realiza automáticamente, crea el usuario `ml_lector` y puede tardar más de media hora. Cuando aparezca el mensaje **«Base celeste_ml lista»**, ejecutar:

```powershell
docker compose --profile base run --rm proyecto python src/correr_todo.py --rapido
```

Para abrir Jupyter desde Docker, ejecutar el siguiente comando y entrar a `http://localhost:8888`:

```powershell
docker compose up proyecto
```

Si es necesario eliminar la base de Docker para volver a importarla desde cero:

```powershell
docker compose --profile base down -v
```

### Abrir los notebooks sin Docker

Para trabajar con los notebooks en JupyterLab desde el entorno local:

```powershell
.venv\Scripts\python.exe -m jupyterlab
```

## Etapas del análisis y resultados

Organizamos el trabajo en varios notebooks y scripts. Cada uno responde una pregunta del estudio y aporta resultados a distintas secciones del artículo.

| Paso | Archivo | Qué analizamos | Sección del artículo | Resultado principal |
|---|---|---|---|---|
| 1 | `01_latencia_B.ipynb` | Periodo de resguardo B. | C.2.1, Tabla 6 | Estimación inicial de siete semanas. La separación de ocupantes se revisa en el notebook 03. |
| 2 | `02_pausas_delta.ipynb` | Umbral de cese δ. | C.2.1 | δ = 22, condicionado al corte de 30 días; no es una estimación independiente. |
| 3 | `03_cupos_reciclados.ipynb` | Tramos de identidad y criterio de cese. | Tabla 1 (% de cupos) | Se considera moroso a quien termina con saldo mayor que cero; su cupo no se reutiliza. Se utiliza δ = 30 por la regla administrativa, pendiente de validar con el docente. |
| 4 | `04_poblacion_etiqueta.ipynb` | Población, fechas de observación t₀ y variable objetivo. | Tabla 1 (prevalencia) | Con W=4, B=6 y H=16: 4910 filas, 612 vendedores, 118 con y=1, prevalencia de 4.54 % y censura de 7.1 %. |
| 4b | `04b_nuevos_primeros_dias.ipynb` | Estudio complementario de vendedores nuevos. | Pendiente de validar | En la observación del día 14 y H=16, se incluyen 1604 vendedores; 393 presentan el evento (24.5 %). |
| 4c | `04c_dinero_e_ids.ipynb` | Conveniencia económica y aporte del IDS. | Pendiente de validar | Suspender operaciones no resulta conveniente: la ganancia en riesgo es aproximadamente 16 veces la deuda. No se demuestra una mejora con IDS en este análisis. |
| 4d | `04d_tope_saldo.ipynb` | Simulación de límites de saldo. | No concluyente | Ya existe un límite real, pero no se dispone de su historial en esta copia. Ninguna alternativa demuestra una ganancia económica. |
| 5 | `05_variables.ipynb` | Comparación de 141 variables en ocho grupos y 255 combinaciones. | Tabla 5, IV.E | AUC ≈ 0.73 en el estudio principal (contexto + dinero) y ≈ 0.75–0.76 en nuevos (índice + dinero). La dinámica por sí sola aporta poco. |
| 6 | `06_modelos_y_baselines.ipynb` | Modelos de referencia, árboles e hipótesis de la Etapa 1. | III.D, IV.E | En el estudio principal destaca la regresión logística. En nuevos, el promedio de logística y LightGBM alcanza 0.77. La hipótesis principal no se respalda en desarrollo. |
| 6b | `src/modelos_extra.py` | Comparación con CatBoost, EBM, HistGB, MLP, SVM, kNN, naive Bayes y TabPFN v2. | IV.E | Según la regla de selección definida, se elige logística para el estudio principal y el promedio de logística con CatBoost para nuevos. |
| 6c | `src/diagnostico_modelo.py` | Curvas de aprendizaje, sobreajuste, errores y costo de búsqueda. | 2.4 | Brecha de 0.058 en el principal (moderada) y de 0.176 en nuevos (sobreajuste), aunque la validación todavía mejora. |
| 6d | `src/ablacion_ids.py` | Aporte del grupo IDS al modelo de nuevos. | 2.4.4 | Al retirar el grupo I, el AUC baja de 0.7721 a 0.7509; IC de la caída: −0.036 a −0.006. |
| 6e | `src/explicabilidad.py` | Explicaciones SHAP globales, individuales y su estabilidad. | 2.5 | Las variables monetarias representan el 48 % en el principal y el 44 % en nuevos. En el principal también destaca la antigüedad. |
| 7 | `07_prueba_final.ipynb` | Evaluación final con datos de 2025–2026. | IV.D, C.5 | AUC de 0.782 (0.730–0.829) en nuevos y 0.656 (0.561–0.745) en el principal. La hipótesis no se respalda en ninguno. |

## Diagnóstico de los modelos

Además de comparar los resultados de los modelos, revisamos cómo aprenden, qué errores cometen y si muestran señales de sobreajuste. Estos análisis corresponden a los pasos `06c` y `06d`, que también se incluyen al ejecutar el proyecto con `--sin-base --rapido`.

Si se necesita ejecutar solamente el diagnóstico:

```powershell
.venv\Scripts\python.exe src\correr_todo.py --solo 06c
```

El script `src/diagnostico_modelo.py` tarda aproximadamente siete minutos. Genera curvas de aprendizaje, compara los resultados de entrenamiento y validación, analiza falsos positivos y falsos negativos, y registra el costo de la búsqueda de hiperparámetros.

Para evitar utilizar información de la evaluación final durante el desarrollo, este diagnóstico trabaja únicamente con observaciones anteriores a 2025 (`t₀ < 2025`). Los resultados se guardan en `resultados/diagnostico/`, en archivos PNG, CSV y `resumen.json`. Los CSV no se incluyen en Git.

Los tiempos de `costo_busqueda` son mediciones realizadas durante la ejecución, así que pueden cambiar según la computadora. En el caso de los vendedores nuevos, evaluamos el modelo final completo: el promedio por rangos de la regresión logística y cinco semillas de CatBoost.

Por otra parte, `src/ablacion_ids.py` (paso `06d`) permite comprobar cuánto aporta el Índice de Desarrollo Social al modelo de nuevos. Comparamos las variables de los grupos **I+N+D+M+P** con una versión que excluye I (**N+D+M+P**), manteniendo las mismas particiones y semillas.

Este análisis tarda menos de un minuto y guarda sus resultados en `resultados/diagnostico/ablacion_ids.json`. Al quitar el IDS, el AUC de desarrollo disminuye de 0.772 a 0.751. Aunque esto sugiere que el índice aporta información al modelo, todavía existe una limitación importante: no contamos con su serie histórica.

## Explicabilidad de los resultados

Para entender mejor las predicciones utilizamos **SHAP**, una técnica que ayuda a identificar qué variables influyen en los resultados de los modelos.

El análisis se realiza con `src/explicabilidad.py` (paso `06e`) y tarda alrededor de tres minutos. Se aplica únicamente a los datos de desarrollo: en cada bloque, el modelo se entrena con su conjunto de entrenamiento y se explica sobre su conjunto de evaluación.

En el **estudio principal**, donde el modelo final es una regresión logística, calculamos SHAP exacto en unidades de *log-odds*. Cuando una variable tiene un indicador de dato faltante, su contribución se suma a la de la variable original.

Para el **estudio de vendedores nuevos**, el modelo final combina por rangos la regresión logística y CatBoost. En este caso utilizamos `shap.PermutationExplainer` para explicar el rango asignado a cada observación dentro de su bloque. Es importante aclarar que se está explicando el puntaje final del modelo, no una probabilidad directa. Antes de ordenar, las probabilidades se redondean a diez decimales, lo que puede modificar algunos empates respecto al predictor sin redondear. También calculamos las explicaciones de cada componente por separado.

Los archivos generados se encuentran en `resultados/explicabilidad/`:

- `resumen.json`: las 15 variables principales, su peso por grupo, la estabilidad entre bloques y los casos analizados.
- `global_*.png` y `beeswarm_*.png`: gráficos de importancia global.
- `caso_*_{A,B}.png`: explicaciones de casos individuales.
- `importancia_*.csv`: tablas de importancia, que no se publican en Git.

El texto preparado para el artículo se encuentra en `docs/explicabilidad.md`. También se pueden consultar `docs/metodologia.md` y `docs/diagnostico.md` para revisar las decisiones y los análisis con más detalle.

## Aclaraciones sobre las métricas

Durante el desarrollo revisamos algunos detalles de las métricas para que los resultados fueran más consistentes. A continuación explicamos cómo se manejan la selección del 20 %, el estadístico KS y el Brier.

### Selección del 20 % de mayor riesgo

En los análisis actuales usamos la función `validacion.senalar_top(p, pct=0.2)`. Esta selecciona exactamente `k = max(1, round(n · 0.2))` observaciones, tomando las que tienen mayor puntaje de riesgo.

Cuando varias observaciones empatan justo en el límite de selección, se utiliza un desempate aleatorio con una semilla fija. De esta manera, si se mantiene el mismo orden de las filas, se obtiene siempre el mismo resultado. Sin embargo, cambiar el orden de las filas empatadas podría modificar cuáles quedan seleccionadas.

La función se utiliza en `recall_top`, el tamizaje, la comparación de modelos, el diagnóstico, el análisis de errores, el análisis económico del Paso 5 y los notebooks 04c y 04d. Además, `correr_tamizaje.py` incluye `test_senalar_top()` para comprobar que siempre se seleccionen exactamente k observaciones, incluso cuando hay empates.

Anteriormente se utilizaban tres métodos distintos: `argsort` sin desempate, `sort_values().head(k)` y el cuantil 0.8. Este último podía seleccionar más observaciones de las previstas cuando había empates. Por ejemplo, en el desarrollo del estudio de nuevos seleccionaba 139 en lugar de 137.

**La prueba final es una excepción.** El script `src/prueba_final.py` conserva el cuantil 0.8 para los análisis de equidad y dinero, y el cálculo anterior con `argsort` para recall y precisión al 20 %. Como esa evaluación ya se ejecutó una sola vez y sus puntajes no se guardaron, no se recalculan esas cifras. La diferencia está documentada en el código y en el notebook 07.

### Estadístico KS

La función `validacion.ks` calcula la mayor diferencia absoluta entre la tasa de verdaderos positivos (TPR) y la tasa de falsos positivos (FPR), considerando los distintos umbrales del puntaje mediante `roc_curve`.

Este procedimiento evita que los empates inflen el resultado. Por ejemplo, cuando todos los puntajes son iguales, el KS es cero.

Los análisis extensos (`05d`, `06a` y `06b`) generan la versión actualizada del KS solamente si se ejecutan sin `--rapido`. Por eso, algunos CSV del paquete de datos pueden conservar valores de la versión anterior. En modelos triviales, por ejemplo, el KS antiguo podía ser 0.49 mientras que el nuevo es 0. Para actualizar esos archivos, es necesario volver a ejecutar los análisis y generar nuevamente el paquete.

El KS de la prueba final sigue siendo el de la versión anterior, ya que esa evaluación no debe repetirse.

### Métrica Brier

Decidimos retirar el Brier de los modelos que combinan puntajes mediante rangos: el modelo final de nuevos, el promedio de logística con LightGBM y las filas correspondientes a la hipótesis en nuevos.

La razón es que esos puntajes, aunque estén entre cero y uno, **representan rangos y no probabilidades calibradas**. Por eso, el notebook 07 deja esa métrica sin valor en dichos casos.

Para obtener probabilidades calibradas sería necesario realizar una calibración con datos de entrenamiento y desarrollo y, posteriormente, evaluarla con los puntajes de prueba. Como esos puntajes no se conservaron, no es posible hacer esa evaluación sin repetir la prueba final. La tabla original permanece en `resultados/prueba_final/registro.txt`.

En los demás modelos se conserva el Brier como dato de referencia, pero no lo utilizamos para comparar modelos ni como evidencia de calibración. Por ejemplo, la regresión logística del estudio principal, entrenada con `class_weight = balanced`, no está calibrada: obtiene un Brier de 0.127, mientras que predecir siempre que un vendedor no cae obtiene 0.041.

## Reproducibilidad y limitaciones

Buscamos que los análisis se puedan revisar y reproducir, pero hay algunas condiciones que es importante tener presentes al interpretar los resultados.

- **Ejecución con el paquete de datos.** Verificamos que `src/correr_todo.py --sin-base --rapido` permite reconstruir las variables, el tamizaje, el diagnóstico, la ablación del IDS, la explicabilidad y los notebooks 05 a 07 sin errores. Sin `--rapido`, también se ejecutan los análisis extensos, que tardan alrededor de una hora y media. La prueba final no se vuelve a ejecutar.
- **Ejecución con la base original.** El repositorio incluye el código de extracción y los notebooks 01 a 04d, pero no los datos privados de la empresa. Además, esta ruta completa no se verificó de principio a fin en la última ejecución.
- **Índice de Desarrollo Social.** Utilizamos la edición 2023 del IDS para todo el periodo porque no contamos con valores históricos. Aunque el grupo I mejora el AUC de desarrollo en el estudio de nuevos, parte de esa información no estaba disponible en las fechas de observación más antiguas. Esto limita la interpretación del resultado.
- **Tramos de ocupación.** Para definir los periodos en que cada cupo estuvo ocupado utilizamos la historia completa de la base, no únicamente la información que se conocía en cada fecha de corte.
- **Explicabilidad.** Las explicaciones corresponden a los datos de desarrollo, no a las predicciones de la prueba final. En nuevos, SHAP ofrece una aproximación basada en permutaciones que supone independencia entre variables y explica rangos dentro de cada bloque, no probabilidades. En el estudio principal, la importancia de las variables cambia bastante entre bloques (Spearman 0.50), por lo que las primeras posiciones son las más confiables.

Estas limitaciones no impiden analizar los resultados, pero sí deben considerarse antes de sacar conclusiones generales o utilizar los modelos en un entorno real.

## Cómo preparar el paquete de datos

Si ya se ejecutó el proyecto completo y se necesita compartir los archivos para reproducir los análisis sin acceso a la base original, se puede generar el paquete desde esa copia con:

```powershell
.venv\Scripts\python.exe src\empaquetar_datos.py
```

El script crea `paquete_datos_AAAAMMDD.zip`, que incluye la carpeta `datos/` y los resultados que Git no almacena.

Antes de compartirlo, es indispensable revisar que las tablas no contengan información personal o identificable, como nombres, correos electrónicos, teléfonos o tiendas. **Este paquete debe enviarse únicamente por un canal privado y nunca publicarse en el repositorio.**
