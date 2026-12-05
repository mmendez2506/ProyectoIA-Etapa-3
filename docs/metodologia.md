# Metodología definitiva

Sección 1 del artículo de la Etapa 2 (Track A: ML tabular y explicabilidad). Predicción del abandono con deuda de vendedores de lotería de Celeste. Todas las cifras salen de los notebooks `01` a `07` del repositorio; las figuras están en `resultados/figuras/`.

## Visión general

Se predice, para cada vendedor, si en las próximas semanas abandona la venta dejando una deuda sin pagar. Es una clasificación binaria sobre datos tabulares, con clase positiva rara (cerca del 4 % de las observaciones), historial dependiente del tiempo y una etiqueta que no existe como columna: se construye a partir de un hecho contable (la oficina marca el saldo como deuda) y uno conductual (el vendedor deja de vender).

Las decisiones se tomaron en cadena y cada una tiene su notebook:

| Decisión | Valor | Evidencia | Notebook |
|---|---|---|---|
| Periodo de resguardo B | 6 semanas | p95 de latencia de pago por tramo = 37 días | 01, 03 |
| Umbral de cese δ | 30 días | Regla de la administración; la curva depende del corte de identidad | 02, 03 |
| Identidad del ocupante | Pausa > 30 días parte el tramo, salvo después de r_i en cupos morosos | Cambio de comisión tras pausas vs. placebo de 7.3 % | 03 |
| Ventana de historia W | 4 semanas | Compromiso entre positivos disponibles y 4 semanas mínimas de historia | 04, 05 |
| Horizonte H | 16 semanas | Prevalencia 4.54 % (3.83 % con H = 12, 2.43 % con H = 8) | 04, 05 |
| Mínimo de actividad K | 5 días con venta en W | K entre 1 y 10 casi no cambia las filas | 04 |
| Partición | 4 bloques semestrales 2023–2024; prueba 2025–2026 | Prevalencia anual estable (3.8–5.4 %) | 04, 05 |
| Estudio adicional | Vendedores nuevos, foto el día 14 | 76.7 % de los morosos no tiene historia B + W | 04b |

### Tabla 1. Conjuntos de datos usados

| Estudio / conjunto | Filas | Vendedores | Positivos | Vend. positivos | Prevalencia % |
|---|---|---|---|---|---|
| Principal, desarrollo (t₀ < 2025) | 3,256 | 435 | 155 | 80 | 4.8 |
| Principal, prueba final (2025–2026) | 1,654 | 217 | 68 | 41 | 4.1 |
| Principal, total | 4,910 | 612 | 223 | 118 | 4.54 |
| Nuevos (K = 14, H = 16), desarrollo | 1,186 | 1,113 | 281 | 281 | 23.7 |
| Nuevos (K = 14, H = 16), prueba final | 418 | 306 | 112 | 112 | 26.8 |
| Nuevos (K = 14, H = 16), total | 1,604 | — | 393 | 393 | 24.5 |

## 1.1 Datos y población

### Origen
Los datos provienen de una copia de la base operativa de Celeste (respaldo del 23 de octubre de 2026), propietaria, que no se publica ni se versiona. La base registra cierres de caja diarios, tiquetes vendidos (con hora y producto), pagos, préstamos y envíos para premios, eliminaciones de tiquetes y los movimientos de la cuenta de deudas. Los datos llegan hasta el 12 de septiembre de 2026.

Se extrajeron solo vendedores reales (`es_test = 0`, tipo `Vendedor`): 1,511 cupos con ventas y 202,980 días con venta (`src/extraer_base.py`).

Las columnas `ip` y `os_browser` de las tablas de tiquetes están vacías en el 100 % de las filas, en todos los años (80,550 filas en `archivar_tiquetes` y 47,519 en `tiquetes`). Por eso las variables de huella digital (Berg et al. [19]) quedaron fuera del diseño; se declara como cambio respecto de la Etapa 1.

### Cupos, tramos y ocupantes
El `user_id` no equivale a una persona: un cupo puede reasignarse tras cada cierre de mes y la base no guarda quién lo ocupó. Si cada `user_id` se tratara como una persona, no habría respuesta a "¿cuántos días sin vender equivalen a abandonar?": incluso tras 180 días sin vender, el 21.7 % de las pausas se reanudaba.

| Días sin vender (d) | Pausas que llegaron a d | Se reanudaron | P(reanuda \| d) |
|---|---|---|---|
| 7 | 2,580 | 1,535 | 0.595 |
| 14 | 2,018 | 973 | 0.482 |
| 30 | 1,757 | 712 | 0.405 |
| 60 | 1,607 | 562 | 0.350 |
| 90 | 1,507 | 462 | 0.307 |
| 180 | 1,335 | 290 | 0.217 |
| 365 | 1,209 | 164 | 0.136 |

Por eso se define el **tramo**: un periodo continuo de actividad de un cupo tratado como una misma persona. La regla viene de la administración y se verificó con cuatro pruebas (notebook 03):

- **Día del mes.** Las reanudaciones en los días 1 a 5 son el 17.4 % frente al 16.4 % esperado si fueran uniformes: señal débil.
- **Cruce de cierre.** Las pausas cruzan un cierre de mes apenas más que por azar (exceso de 29 pausas sobre 831, z = 2.17).
- **Cambio de perfil.** Se comparó la comisión 60 días antes y después de cada pausa. El cambio sube con la duración: 10.9 % en pausas de 7 a 13 días, 28.3 % en las de 31 a 60 y 58.5 % en las de 121 a 365, contra un placebo de 7.3 % (n = 1,856). Con deuda registrada en una pausa corta, 21.0 % frente a 10.5 %.
- **Revisión de la comisión.** La correlación venta–tasa dentro del vendedor es −0.011 (diaria) y −0.026 (mensual). Aun así, la misma persona puede volver con otra comisión negociada, así que la comisión es un indicio y no prueba un cambio de persona.

![Cambio de perfil tras una pausa](../resultados/figuras/03_cambio_perfil.png)

*Figura 1. Cambio de perfil (comisión) tras una pausa, según su duración, contra el placebo. Elaboración propia, notebook 03.*

Definición adoptada:

- **Cupo moroso**: su saldo final en la tabla de deudas es mayor que cero. No se reutiliza: su ocupante es el último.
- **Cupo normal** (sin deuda o con deuda pagada): se reutiliza, y el cambio de ocupante se reconoce por 30 días o más sin ventas.
- **r_i**: inicio del último episodio de deuda sin pagar (la última `Deuda` que parte de saldo cero). Se separa porque tras una deuda pagada la comisión cambia mucho más (60.6 %) que tras una sin pagar (35.4 %).
- Antes de r_i, una pausa de más de 30 días parte tramos; después de r_i no.

Resultado: 2,073 tramos en 1,511 cupos; 383 cupos (25.3 %) quedan partidos. Hay 752 ocupantes morosos, 165 sin pago real registrado. La regla alternativa con señales cortas daba 2,305 tramos y 485 cupos partidos (32.1 %); se descartó como regla principal porque esas señales tienen ruido y usan datos posteriores a la pausa.

## 1.2 Etiqueta y diseño temporal

### Fotos mensuales
Cada observación es una foto de un tramo el día 1 de un mes (t₀). El modelo solo usa información anterior a t₀ − B, resumida en una ventana de W semanas, y el desenlace se observa en las H semanas posteriores a t₀.

### Periodo de resguardo B
Antes de construir variables se midió cuánto tarda la oficina en marcar la deuda tras la última actividad. La razón es la fuga de etiqueta (Apicella et al. [14]): si la deuda se marcara con una regla fija, "días desde el último pago" predeciría la etiqueta por construcción. Una franja antes de t₀ que el modelo no puede mirar (B) lo evita.

Tres decisiones de datos fueron críticas. (1) La última venta se calculó con la tabla de cierre de caja y no con la de tiquetes (9 millones de filas sin índice por usuario); en una muestra de 60 vendedores coinciden en el 96.7 %. (2) El último pago excluye `metodo_pago = 'Deuda'`, porque es la reclasificación misma y no un pago real; contarlo habría dado latencia de pago 0 siempre. (3) La etiqueta usa la fecha contable de la deuda (`date`), pero en producción el modelo la conocería en `created_at` (mediana 6 días, media 21.8, máximo 1,217): limitación documentada.

| Medida | p5 | p25 | p50 | p75 | p90 | p95 | p99 | % en la moda |
|---|---|---|---|---|---|---|---|---|
| lat_venta (días) | 0 | 3 | 6 | 13 | 24 | 31 | 56 | 9.3 |
| lat_pago (días) | 0 | 4 | 9 | 20 | 36 | 49 | 164.8 | 8.8 |
| lat_registro (días) | 1 | 1 | 6 | 21 | 45.8 | 83.6 | 216.4 | 28.8 |

Ningún valor concentra más del 10 %: no hay una regla del tipo "N días desde el último movimiento". Recalculado por tramo, el p95 de la latencia de pago es de 37 días y el de venta de 28. Se eligió **B = 6 semanas**, que protege ambas recencias.

![Latencia](../resultados/figuras/01_latencia.png)

*Figura 2. Latencia entre la última venta o pago y la marca de deuda. Elaboración propia, notebook 01.*

Sensibilidad a B (H = 16, estudio principal, notebook 05): quitar el resguardo infla el AUC.

| B (semanas) | Filas | Positivos | Vend. positivos | AUC | Recall@20 % |
|---|---|---|---|---|---|
| 0 | 4,067 | 287 | 161 | 0.8014 | 0.618 |
| 2 | 3,872 | 237 | 124 | 0.7524 | 0.429 |
| 4 | 3,487 | 186 | 94 | 0.7333 | 0.451 |
| **6** | 3,256 | 155 | 80 | 0.7288 | 0.432 |
| 7 | 3,162 | 144 | 72 | 0.7413 | 0.484 |
| 9 | 2,893 | 118 | 59 | 0.6888 | 0.434 |

### Umbral de cese δ
La Etapa 1 proponía estimar δ como el menor número de días tal que al menos el 95 % de las pausas que llegaron a esa duración no se reanudaron, cuidando la censura a la derecha. Sobre los tramos con la regla de 30 días la curva da δ = 22 (primer d con P(reanuda) ≤ 5 %). Pero δ se mueve casi proporcional al corte de identidad (δ/corte entre 0.64 y 0.86: corte 30 → 22; 60 → 39; 90 → 64), así que no es evidencia independiente. Se fijó **δ = 30 días**, que coincide con la regla de reutilización de cupos de la administración. Cuesta entre 70 y 90 positivos frente a δ = 22; δ = 14 y 22 quedan como sensibilidad.

| d (días) | Llegaron | Reanudaron | P(reanuda) |
|---|---|---|---|
| 1 | 12,964 | 10,902 | 0.841 |
| 7 | 2,893 | 831 | 0.287 |
| 14 | 2,331 | 269 | 0.115 |
| 21 | 2,173 | 111 | 0.051 |
| 22 | 2,158 | 96 | 0.044 |
| 28 | 2,088 | 26 | 0.012 |
| 30 | 2,070 | 8 | 0.004 |

![Curva de reanudación](../resultados/figuras/02_delta.png)

*Figura 3. Probabilidad de que una pausa se reanude según los días sin vender. Elaboración propia, notebook 02.*

### Definición formal de la etiqueta
Una observación (i, t₀) entra a la población en riesgo si cumple a la vez:

1. Tiene al menos B + W de historia dentro de su tramo.
2. Tiene al menos K = 5 días con venta en W.
3. Sigue activo en t₀: lleva menos de δ días sin vender.
4. No ha tenido el evento: t₀ < r_i.
5. Su desenlace es observable: t₀ + H no pasa de la fecha de corte (12 de septiembre de 2026).

**y = 1** si en (t₀, t₀ + H] se registra la deuda r_i **y** el cese queda confirmado: al terminar H lleva al menos δ días sin vender. La Etapa 1 pedía que el cese *empezara* dentro de H; en t₀ no se distingue una pausa corta de un abandono. Frente a la definición que solo exige deuda, la concordancia es 97.7 % con kappa de Cohen 0.783. El 34.0 % de las observaciones con deuda sigue vendiendo hasta el final de H.

| | Con cese | Sin cese |
|---|---|---|
| Con deuda | 223 | 115 |
| Sin deuda | 1,057 | 3,515 |

### Configuración de W, H y K
Se midió primero cuántos datos deja cada configuración (27 combinaciones de W ∈ {4, 8, 12}, B ∈ {4, 6, 7}, H ∈ {8, 12, 16}), sin mirar el AUC.

| W | B | H | Filas | Vendedores | Positivos | Vend. positivos | Prevalencia % |
|---|---|---|---|---|---|---|---|
| 4 | 6 | 8 | 5,101 | 628 | 113 | 101 | 2.22 |
| 4 | 6 | 12 | 5,005 | 622 | 176 | 111 | 3.52 |
| **4** | **6** | **16** | 4,910 | 612 | 223 | 118 | 4.54 |
| 8 | 6 | 16 | 4,367 | 480 | 168 | 83 | 3.85 |
| 12 | 6 | 16 | 3,916 | 394 | 128 | 64 | 3.27 |

Referencia: **W = 4, B = 6, H = 16**. Aumentar W reduce los positivos disponibles (118 vendedores con W = 4, 83 con W = 8, 64 con W = 12); aumentar H aumenta los positivos; H = 16 hace comparable este estudio con el de vendedores nuevos. En sensibilidad, W = 8 da AUC 0.7328 (108 positivos) y W = 12 baja a 0.6631.

| K | Filas | Vendedores | Positivos | Vend. positivos | Prevalencia % |
|---|---|---|---|---|---|
| 1 | 4,939 | 612 | 227 | 118 | 4.60 |
| 3 | 4,930 | 612 | 226 | 118 | 4.58 |
| **5** | 4,910 | 612 | 223 | 118 | 4.54 |
| 10 | 4,810 | 605 | 219 | 117 | 4.55 |
| 20 | 4,377 | 563 | 181 | 104 | 4.14 |

Las reglas de población se comprobaron de nuevo sobre el resultado, fila por fila. Todos los controles pasan.

## 1.3 Población final y alcance del modelo

El estudio principal contiene 4,910 observaciones de 612 tramos, 223 positivas (4.54 %) de 118 vendedores. Con esa prevalencia el accuracy no sirve: un modelo que siempre prediga "no cae" acertaría el 95.5 % sin detectar a nadie.

| Año | Filas | Positivos | Vendedores | Prevalencia % |
|---|---|---|---|---|
| 2022 | 1,051 | 57 | 222 | 5.42 |
| 2023 | 1,090 | 45 | 190 | 4.13 |
| 2024 | 1,115 | 53 | 199 | 4.75 |
| 2025 | 1,182 | 45 | 186 | 3.81 |
| 2026 (parcial) | 472 | 23 | 132 | 4.87 |

![Positivos por año](../resultados/figuras/04_positivos_por_anio.png)

*Figura 4. Positivos y prevalencia por año de la foto. Elaboración propia, notebook 04.*

### Pérdida de morosos
De 752 ocupantes morosos, solo 118 (15.7 %) llegan a tener una foto con y = 1:

| Condición | Ocupantes | % |
|---|---|---|
| Al menos una foto con y = 1 | 118 | 15.7 |
| Entra a la población pero nunca y = 1 | 26 | 3.5 |
| **Historia menor que B + W** | **577** | **76.7** |
| Deuda demasiado reciente (censura) | 8 | 1.1 |
| Otra condición (activo o K) | 23 | 3.1 |

La mediana de historia previa a r_i es de 30 días (p25 = 13; p75 = 67; p90 = 162). Por lo tanto, el modelo principal predice el abandono con deuda de vendedores con cierta antigüedad; este es su alcance declarado, y motiva el estudio de vendedores nuevos (1.6).

## 1.4 Variables

141 variables en 8 grupos (`src/variables.py`), todas calculadas solo con datos anteriores al corte efectivo (t₀ − B).

| Letra | Grupo (n.º de variables) | Qué mide | Ejemplos |
|---|---|---|---|
| C | Contexto (4) | Quién es el vendedor y cuándo | Antigüedad, primer ocupante del cupo, mes (seno y coseno) |
| I | Índice social (7) | Contexto del cantón (IDS, [22]) | IDS y sus dimensiones |
| N | Niveles (9) | Cuánto vende | Venta total, días con venta, tiquete medio, comisión |
| D | Dinámica (15) | Cómo cambia su conducta | Tendencia, variabilidad, pausas, recencia |
| M | Dinero (18) | Saldo y pagos | Saldo frente a la venta, pagos, días con saldo, días sin pagar |
| P | Producto y horario (16) | Qué y cuándo vende | País del sorteo, reventado, franja |
| L | Operación (6) | Señales operativas | Eliminados, reimpresos, apostadores |
| T | catch22 (66) | Forma de las series ([24]) | 22 medidas sobre venta, saldo y pago |

Muchas variables de dinero son relativas a la venta de la ventana (por ejemplo `M_saldo_rel = saldo / (ventas + 1)`), lo que permite comparar vendedores de distinto tamaño. Los pagos solo cuentan Transferencia y Efectivo. Las variables de huella digital se descartaron por estar vacías.

**Prueba de no-futuro.** `test_sin_futuro()` (en `src/variables.py`, invocada desde `src/construir_paneles.py`) altera todo dato posterior al corte en 400 filas por tabla y exige que ninguna variable cambie.

## 1.5 Partición, pipeline y prevención de data leakage

### Partición cronológica
El desarrollo usa solo fotos con t₀ anterior al 1 de enero de 2025 (3,256 observaciones, 155 positivos, 80 vendedores positivos; 4.8 %). La prueba final usa 2025–2026, que no se miraron durante el desarrollo.

La validación es hacia adelante en el tiempo, con cuatro bloques semestrales (`src/validacion.py`). Para cada bloque se entrena solo con observaciones cuyo desenlace terminó antes de que el bloque empezara, y se excluyen del entrenamiento los vendedores que se evalúan. El código lo comprueba con aserciones.

| Bloque | Filas de entrenamiento | Positivos en entrenamiento | Filas de evaluación | Positivos en evaluación | Vendedores evaluados |
|---|---|---|---|---|---|
| 2023-S1 | 338 | 45 | 567 | 30 | 146 |
| 2023-S2 | 731 | 74 | 523 | 15 | 126 |
| 2024-S1 | 1,037 | 92 | 546 | 31 | 139 |
| 2024-S2 | 1,353 | 123 | 569 | 22 | 145 |

El entrenamiento crece porque acumula desenlaces ya terminados. Los bloques de evaluación tienen entre 15 y 31 positivos, por lo que el AUC por bloque es muy ruidoso y se promedia con intervalos bootstrap. Las fotos de 2022 solo participan como entrenamiento.

### Pipeline
El preprocesamiento se ajusta dentro de cada bloque de entrenamiento. Logística: imputación por la mediana con indicador de faltante, `QuantileTransformer` (200 cuantiles, salida normal) y regresión logística (C = 0.05, `class_weight = balanced`). LightGBM: 200 árboles, tasa de aprendizaje 0.03, 7 hojas, mínimo 25 muestras por hoja, 60 % de columnas por árbol, lambda 5. Los modelos de árboles (LightGBM y CatBoost) se promedian sobre 5 semillas; la regresión logística es determinista y se ajusta una sola vez; las columnas constantes o vacías en el entrenamiento se descartan.

### Selección de grupos y modelo
Se probaron las 255 combinaciones de grupos con dos modelos en los cuatro bloques (`src/correr_tamizaje.py`). Mejor del estudio principal: contexto + dinero + producto con logística, AUC 0.7394 (IC 95 %: 0.653–0.822); contexto + dinero (22 variables) logra 0.7288. En nuevos: índice + niveles + dinámica + dinero + producto con LightGBM (0.7598); índice + dinero logra 0.7462 con 25 variables. Como se probaron muchas combinaciones sobre los mismos bloques, el mejor resultado es algo optimista, por eso se informa también el conjunto más simple equivalente.

### Controles de fuga
1. **Etiquetas barajadas**: AUC 0.504 (rango 0.471–0.544) en principal y 0.493 (0.465–0.512) en nuevos.
2. **Solo ruido**: 0.478 y 0.541.
3. **Sensibilidad a B**: quitar el resguardo infla el AUC de 0.7288 a 0.8014.
4. **No-futuro**: ninguna variable cambia al alterar los datos posteriores al corte.

En nuevos, además, la prueba de resguardo G (quitar a quienes caen en los primeros G días tras la foto) mantiene el AUC de la venta total: 0.649 (G = 0), 0.651 (7), 0.644 (14), 0.652 (28), 0.628 (42).

## 1.6 Estudio adicional: vendedores nuevos

Como el estudio principal deja fuera al 76.7 % de los morosos, se diseñó un estudio complementario que se evalúa por separado. Un vendedor nuevo es un tramo que empieza desde enero de 2022. Cada persona tiene una única foto el día K de su vida como vendedor (K ∈ {7, 14, 21}); si cae en deuda antes, no entra. El desenlace es deuda sin pagar dentro de las H semanas siguientes (`y_deuda`) o, más estricto, deuda seguida de abandono (`y_abandono`).

| K | H | Vendedores | y_deuda | % deuda | y_abandono | % abandono | Cayó antes | Censurados |
|---|---|---|---|---|---|---|---|---|
| 7 | 8 | 1,800 | 439 | 24.4 | 326 | 18.1 | 101 | 49 |
| 7 | 16 | 1,706 | 482 | 28.3 | 435 | 25.5 | 101 | 143 |
| 14 | 8 | 1,690 | 356 | 21.1 | 270 | 16.0 | 207 | 53 |
| **14** | **16** | 1,604 | 393 | 24.5 | 349 | 21.8 | 207 | 139 |
| 21 | 8 | 1,595 | 277 | 17.4 | 214 | 13.4 | 297 | 58 |
| 21 | 16 | 1,523 | 320 | 21.0 | 282 | 18.5 | 297 | 130 |

La venta de los primeros 14 días ordena el riesgo: AUC 0.649 (venta total) y 0.622 (venta media). Del 25 % que menos vende cae el 10.5 %; del 25 % que más vende, el 35.9 %. El patrón aparece cada año (AUC entre 0.638 y 0.720). Es correlacional: vender más implica manejar más dinero ajeno. Un sesgo posible: "deuda sin pagar" usa el saldo final, y las deudas recientes han tenido menos tiempo de pagarse (2026: 33.6 %); no se midió.

![Venta inicial](../resultados/figuras/04b_venta_inicial.png)

*Figura 5. Porcentaje de vendedores nuevos que caen en deuda según su venta en los primeros 14 días. Elaboración propia, notebook 04b.*

## 1.7 Prueba final congelada

Los datos de 2025 y 2026 no se usaron en ninguna decisión. Antes de ejecutarla, el plan completo (configuración, variables, modelo y métricas) se congeló en el commit `6ee8219`. `src/prueba_final.py` se niega a correr si el plan no está en un commit, y se ejecutó una sola vez; no debe volver a ejecutarse. En el estudio principal la prueba tiene 1,654 filas, 68 positivos y 41 vendedores positivos; en nuevos, 418 filas con 112 positivos. Los intervalos son bootstrap pareado por vendedor (1,000 repeticiones). Los resultados van en la sección 2.

## 1.8 Cambios respecto de la Etapa 1

| Elemento | Etapa 1 | Versión final | Por qué cambió |
|---|---|---|---|
| Umbral de cese δ | Estimar con la curva | δ = 30 días | La curva depende del corte de identidad; 30 días es la regla de la administración |
| Etiqueta | El cese debe empezar dentro de H | El cese se confirma (≥ δ días sin vender) al terminar H | En t₀ no se distingue pausa corta de abandono; concordancia 97.7 %, kappa 0.783 |
| Unidad de actividad | K transacciones | K = 5 días con venta | Unidad más estable |
| Identidad | Un `user_id` es una persona | Tramos | Un cupo se reasigna |
| B | Percentil 95 de la latencia | 6 semanas (p95 de pago por tramo = 37 días) | Se aplica la regla sobre tramos |
| Huella digital | `ip` y `os_browser` | Eliminadas | Columnas 100 % vacías |
| Estudio adicional | No existía | Vendedores nuevos | 76.7 % de morosos sin historia B + W |

## 1.9 Limitaciones

- No existe un registro de quién ocupó cada cupo; la regla de identidad se valida de forma indirecta.
- En producción el modelo conocería la deuda en `created_at` (mediana 6 días), no en `date`.
- El estudio principal cubre vendedores con al menos 10 semanas de historia: 76.7 % de los morosos queda fuera.
- Con 80 vendedores positivos en desarrollo y 41 en la prueba, los intervalos son amplios.
- La búsqueda de grupos sobre los mismos bloques sesga el mejor resultado hacia arriba.
- "Deuda sin pagar" usa el saldo final y puede sobreestimar las deudas recientes.
- Algunos morosos siguen vendiendo mucho después de r_i (cupos 63, 178, 211, 1008, 1029); no se resolvió si son errores de registro.
- El patrón en vendedores nuevos es correlacional.

## Referencias

[14] A. Apicella, F. Isgrò, and R. Prevete, "Don't push the button! Exploring data leakage risks in machine learning and transfer learning," *Artificial Intelligence Review*, vol. 58, no. 11, art. 339, 2025, doi: 10.1007/s10462-025-11326-3.

[19] T. Berg, V. Burg, A. Gombović, and M. Puri, "On the rise of FinTechs: Credit scoring using digital footprints," *The Review of Financial Studies*, vol. 33, no. 7, pp. 2845–2897, 2020, doi: 10.1093/rfs/hhz099.

[22] Ministerio de Planificación Nacional y Política Económica (MIDEPLAN), *Índice de Desarrollo Social 2023*, San José, Costa Rica, 2024.

[24] C. H. Lubba, S. S. Sethi, P. Knaute, S. R. Schultz, B. D. Fulcher, and N. S. Jones, "catch22: CAnonical Time-series CHaracteristics," *Data Mining and Knowledge Discovery*, vol. 33, no. 6, pp. 1821–1852, 2019, doi: 10.1007/s10618-019-00647-x.
