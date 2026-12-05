# Explicabilidad de los modelos finales

Sección 2.5 del artículo de la Etapa 2. Todas las cifras salen de `src/explicabilidad.py` (resultados en `resultados/explicabilidad/`) y usan solo datos de desarrollo (t₀ < 2025). La prueba final no se toca.

## 2.5.1 Método

Se explican los dos modelos finales tal como se eligieron en el plan congelado: la regresión logística regularizada sobre contexto, dinero y producto (C+M+P) en el estudio principal, y el promedio de rangos de una regresión logística y de CatBoost (cinco semillas) sobre índice social, niveles, dinámica, dinero y producto (I+N+D+M+P) en el de vendedores nuevos. En cada uno de los cuatro bloques de validación temporal se entrenó el modelo con su conjunto de entrenamiento y se explicaron las observaciones del bloque de evaluación, de modo que cada explicación corresponde a una predicción fuera de muestra (2,205 observaciones en el estudio principal y 686 en el de nuevos). El AUC medio de los modelos explicados coincide con el de desarrollo del plan (0.7394 y 0.7721).

Se usaron valores SHAP [12]. En la regresión logística los valores SHAP son exactos: la contribución de cada variable es su coeficiente por la diferencia entre su valor transformado y la media del entrenamiento, en escala de log-odds, y la suma de las contribuciones más el valor base reproduce el log-odds de la predicción. La contribución del indicador de dato faltante de una variable se suma a la de la variable. El promedio de rangos no admite esa descomposición, porque el rango de una observación depende de las demás del lote. Por eso se definió, para cada bloque, la función que asigna a una observación el rango que tendría dentro de su bloque de evaluación; para las observaciones reales esa función reproduce exactamente el puntaje del modelo final (coincide en el 100 % de las filas). Esa función se explicó con el explicador SHAP por permutaciones, que no depende del tipo de modelo, con 100 observaciones de entrenamiento como fondo; sus valores están en puntos de rango (de 0 a 1) y suman el puntaje con un error máximo de 0.0001. Como complemento se calcularon los valores SHAP de cada componente por separado (exactos para la logística y TreeSHAP nativo de CatBoost).

La importancia global de una variable es el promedio del valor absoluto de su SHAP. La dirección es la correlación entre el valor de la variable y su SHAP: positiva si al crecer la variable sube el riesgo y negativa si lo baja. La estabilidad de las explicaciones, que la Etapa 1 se comprometió a medir siguiendo a Chen et al. [13], se evaluó comparando la importancia entre los cuatro bloques: correlación de Spearman media entre los rangos de importancia y coeficiente de Jaccard medio entre los quince primeros. Los valores SHAP explican el comportamiento del modelo, no relaciones causales.

## 2.5.2 Explicación global

**Tabla 1. Las diez variables con mayor peso en el modelo principal (logística; SHAP en log-odds)**

| # | Variable | Grupo | SHAP medio en valor absoluto | Dirección |
|---|---|---|---|---|
| 1 | `C_antiguedad` | contexto | 0.768 | baja el riesgo (−0.95) |
| 2 | `M_dias_prestamo` | dinero | 0.312 | baja el riesgo (−0.70) |
| 3 | `M_log_n_pagos` | dinero | 0.302 | sube el riesgo (+0.90) |
| 4 | `C_primer_tramo` | contexto | 0.263 | sube el riesgo (+0.93) |
| 5 | `M_saldo_medio_rel` | dinero | 0.259 | sube el riesgo (+0.65) |
| 6 | `P_h_medio_pct` | producto y horario | 0.259 | sube el riesgo (+0.97) |
| 7 | `P_reventado_rel` | producto y horario | 0.218 | baja el riesgo (−0.48) |
| 8 | `M_tuvo_deuda_antes` | dinero | 0.206 | sube el riesgo (+0.97) |
| 9 | `M_libro_rel` | dinero | 0.197 | baja el riesgo (−0.54) |
| 10 | `M_cobertura` | dinero | 0.195 | baja el riesgo (−0.90) |

**Tabla 2. Las diez variables con mayor peso en el modelo de vendedores nuevos (promedio de rangos; SHAP en puntos de rango)**

| # | Variable | Grupo | SHAP medio en valor absoluto | Dirección |
|---|---|---|---|---|
| 1 | `M_pendiente_saldo_rel` | dinero | 0.080 | sube el riesgo (+0.69) |
| 2 | `M_saldo_rel` | dinero | 0.044 | sube el riesgo (+0.72) |
| 3 | `M_intervalo_pago_max` | dinero | 0.044 | sube el riesgo (+0.83) |
| 4 | `N_tasa_comision` | niveles | 0.035 | sube el riesgo (+0.77) |
| 5 | `M_utilidad_neg_dias` | dinero | 0.031 | sube el riesgo (+0.84) |
| 6 | `N_log_tiquete_medio` | niveles | 0.030 | sube el riesgo (+0.78) |
| 7 | `M_intervalo_pago_medio` | dinero | 0.029 | mixta (0.00) |
| 8 | `M_pago_rel` | dinero | 0.028 | baja el riesgo (−0.84) |
| 9 | `I_salud` | índice social | 0.027 | baja el riesgo (−0.93) |
| 10 | `M_dias_prestamo` | dinero | 0.027 | sube el riesgo (+0.70) |

**Tabla 3. Peso de cada grupo de variables (proporción de la suma de la importancia) y estabilidad entre bloques**

| Estudio | Dinero | Producto y horario | Contexto | Niveles | Dinámica | Índice social | Spearman entre bloques | Jaccard top 15 |
|---|---|---|---|---|---|---|---|---|
| Principal | 48.1 % | 32.6 % | 19.3 % | — | — | — | 0.499 | 0.413 |
| Nuevos | 43.9 % | 16.5 % | — | 15.7 % | 15.3 % | 8.7 % | 0.737 | 0.626 |

La columna "Dinámica" de la Tabla 3 es el grupo D por su letra. La clasificación del proyecto (`division_dinamica.py`) se fija en lo que mide cada variable: tendencia, variabilidad, recencia o cambio respecto del comportamiento habitual del vendedor. Con ese criterio, algunas variables de dinero y de producto también son dinámicas (por ejemplo la pendiente del saldo y los intervalos entre pagos). La Tabla 3b suma el peso con esa clasificación.

**Tabla 3b. Peso de las variables dinámicas según su clasificación (proporción de la suma de la importancia)**

| Estudio | Dinámicas | Tendencia | Variabilidad | Recencia | Estáticas |
|---|---|---|---|---|---|
| Principal | 10.6 % | 3.5 % | 4.8 % | 2.3 % | 89.4 % |
| Nuevos | 32.6 % | 15.1 % | 14.4 % | 3.0 % | 67.4 % |

![Importancia global del estudio principal](../resultados/explicabilidad/global_principal.png)

*Figura A. Las quince variables con mayor peso en el modelo principal. Rojo: un valor mayor sube el riesgo; azul: lo baja.*

![Valores SHAP del estudio de vendedores nuevos](../resultados/explicabilidad/beeswarm_nuevos.png)

*Figura B. Distribución de los valores SHAP en el estudio de vendedores nuevos; el color indica el valor de la variable.*

Las figuras `global_nuevos.png` y `beeswarm_principal.png` completan el par.

En el estudio de nuevos, las explicaciones de los dos componentes del promedio coinciden solo en parte: la correlación de Spearman entre sus importancias es de 0.407 y comparten 30 % de los quince primeros (Jaccard 0.304). Ambos colocan `M_pendiente_saldo_rel` y `M_saldo_rel` entre sus cinco primeras; la logística da más peso a los intervalos entre pagos y CatBoost a la tasa de comisión, al pago relativo y al tiquete medio. La explicación del promedio se parece más a la de la logística (Spearman 0.881) que a la de CatBoost (0.683).

## 2.5.3 Casos individuales

Se tomaron, en cada estudio, el verdadero positivo y el falso positivo con mayor puntaje entre los señalados (el 20 % de mayor puntaje de cada bloque). Los gráficos de cascada están en `resultados/explicabilidad/caso_<estudio>_<A|B>.png`.

- **Principal, caso A (verdadero positivo, puntaje 0.949).** El riesgo sube por no haber cubierto con pagos la utilidad del periodo (`M_cobertura` = 0, +1.11) y por haber tenido saldo positivo todos los días de la ventana (`M_dias_saldo_pos` = 1, +0.81); `M_log_n_pagos` = 0 empuja en sentido contrario (−1.23). Ambas variables miden los pagos y tienen una correlación de 0.60, de modo que en la logística deben leerse juntas y no por separado.
- **Principal, caso B (falso positivo, puntaje 0.954).** La contribución mayor (+1.70) viene de que falta `P_cambio_mezcla`, que no se puede calcular cuando una de las dos mitades de la ventana no tuvo ventas. Falta en solo el 0.8 % de las observaciones de desarrollo, pero entre ellas cae el 24 %, frente al 4.6 % del resto: el modelo aprendió que un periodo sin ventas dentro de la ventana es señal de riesgo. Le siguen el saldo positivo todos los días (+0.76) y el saldo medio y máximo altos frente a la venta. Este vendedor tenía el perfil de quien cae, pero no cayó.
- **Nuevos, caso A (verdadero positivo, puntaje 0.991).** El saldo creciente frente a la venta (`M_pendiente_saldo_rel`, +0.09) y el saldo alto al cierre de la ventana (`M_saldo_rel`, +0.06) explican la mayor parte; se suman la venta concentrada en la tarde y un tiquete medio alto.
- **Nuevos, caso B (falso positivo, puntaje 0.993).** El mismo patrón de saldo creciente (+0.14) lo lleva arriba; también suma vivir en un cantón con índice económico alto (`I_economico` = 76.8, +0.08). Este vendedor no pagó en sus primeros 14 días, y ese único hecho aparece en tres variables: el intervalo máximo entre pagos vale la ventana completa (14 días, +0.08), el intervalo medio queda sin dato (−0.07) y `M_nunca_pago` = 1 (−0.06). El modelo reparte el efecto entre las tres con signos opuestos; por separado, las dos últimas parecen decir que no pagar baja el riesgo, pero juntas las tres casi se compensan.

Los falsos positivos de mayor puntaje tienen el mismo perfil de dinero que los verdaderos positivos: con la información disponible el modelo no logra separarlos, lo que coincide con lo observado en el análisis de errores (sección 2.4.2).

## 2.5.4 Hallazgos

1. **El dinero es lo que más pesa en los dos modelos.** Las variables de saldo y pagos concentran el 48.1 % del peso en el modelo principal y el 43.9 % en el de nuevos, y en este último ocupan los tres primeros lugares: un saldo que crece frente a la venta, un saldo alto al final de la ventana y más días entre pagos suben el riesgo, y pagar más en proporción a la venta lo baja. Esto confirma, ahora sobre los modelos finales, lo que la selección de grupos del Paso 5 había mostrado.
2. **El modelo principal depende sobre todo de la antigüedad.** `C_antiguedad` pesa 2.5 veces más que la segunda variable y su efecto es negativo (−0.95): a menor antigüedad, más riesgo; ser el primer ocupante del cupo también lo sube. En desarrollo, la antigüedad mediana de quienes caen es de 83 días frente a 222 de quienes no caen. Esto explica la disparidad que reporta el análisis de equidad de la prueba final (se señala al 43 % de los más nuevos y al 12 % de los más antiguos) y el perfil de los verdaderos positivos del análisis de errores (antigüedad mediana de 69.5 días).
3. **El índice de desarrollo social pesa poco y sus dimensiones apuntan en sentidos opuestos.** En el modelo de nuevos el grupo I concentra el 8.7 % del peso. `I_salud` (noveno lugar) baja el riesgo y `I_economico` (decimocuarto) lo sube, aunque ambas son dimensiones del mismo índice. Esa combinación es difícil de interpretar como un efecto socioeconómico y puede reflejar diferencias geográficas entre cantones. Es coherente con la ablación (quitar el grupo baja el AUC 0.021; sección 2.4.4), queda sujeto a que se usó la edición 2023 del índice para todas las fechas y debe leerse junto con la diferencia de detección por zona de la prueba final (64 % frente a 29 %).
4. **La dinámica pesa en el modelo de nuevos, sobre todo la que sale del dinero, y poco en el principal.** Según la clasificación del proyecto, las variables dinámicas suman el 32.6 % del peso en nuevos y el 10.6 % en el principal. En nuevos, la variable que más pesa es dinámica (`M_pendiente_saldo_rel`, 8.5 %), y otras dos más (`M_intervalo_pago_max`, tercer lugar, y `M_intervalo_pago_medio`, séptimo) también lo son; las tres suman cerca de la mitad del peso dinámico. Las variables del grupo D, que vienen de la actividad de venta, pesan 15.3 % y la mejor de ellas, `D_premio_racha`, es la decimoquinta. En el principal hay cinco variables dinámicas, todas de dinero o producto (los intervalos entre pagos, los días desde el último pago, la pendiente del saldo y el cambio de mezcla), y ninguna está entre las quince primeras (la mejor es la 19). Esto no contradice que la hipótesis de la Etapa 1 no quedara respaldada: el peso en SHAP dice cuánto usa el modelo una variable, mientras que la hipótesis compara el AUC de las variables dinámicas con el de las estáticas, y esa diferencia fue negativa y con un intervalo que incluye el cero. Que dos terceras partes del peso sigan en variables estáticas es coherente con ese resultado.
Además, las explicaciones del modelo principal son menos estables que las del de nuevos (Spearman entre bloques de 0.499 frente a 0.737; Jaccard del top 15 de 0.413 frente a 0.626). Con entre 15 y 31 positivos por bloque, solo las primeras posiciones del ranking del estudio principal son confiables, lo que coincide con lo que Chen et al. [13] advierten sobre el desbalance de clases. Algunas variables cambian de dirección entre estudios: `M_dias_prestamo` baja el riesgo en el principal y lo sube en nuevos.

## 2.5.5 Limitaciones

- Los valores SHAP describen cómo usa el modelo cada variable, no causas. Una variable con peso alto puede ser una aproximación de otra que no está en los datos.
- Las variables correlacionadas o que codifican el mismo hecho (número de pagos y cobertura; intervalos entre pagos y "nunca pagó") se reparten el efecto y pueden mostrar signos opuestos; deben leerse en conjunto.
- En el estudio de nuevos, el explicador por permutaciones supone variables independientes al tomar valores del fondo y es una aproximación (con 300 evaluaciones por observación); la explicación es del rango dentro del bloque, no de una probabilidad.
- Antes de ordenar, `explicabilidad.py` redondea las probabilidades a diez decimales, porque CatBoost da diferencias del orden de 1e-16 que cambiarían los rangos. Ese redondeo puede romper algunos empates de otra forma que el predictor original sin redondear, así que el rango explicado coincide con el del modelo final salvo en esos casos.
- Las explicaciones se calcularon en desarrollo. No se explicaron las predicciones de la prueba final, que no se vuelve a correr.
