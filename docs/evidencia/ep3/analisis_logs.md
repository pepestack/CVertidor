# Análisis de registros y trazas (EP3)

Este documento reúne **hechos medidos** en los registros de auditoría. Las secciones marcadas con
`[COMPLETAR POR EL EQUIPO]` quedan para la interpretación, las recomendaciones y las reflexiones del equipo.

## Fuentes

| Carpeta | Contenido | Modelo de decisión |
|---|---|---|
| [`benchmark/`](./benchmark) | 26 ejecuciones del 2026-12-02: 3 ofertas × 5 repeticiones, fallos forzados (con reintentos tras errores 503) y 1 ejecución interrumpida | `respan/span-01-lite` (OpenRouter) |
| [`benchmark_gemini_decision/`](./benchmark_gemini_decision) | 6 ejecuciones del 2026-12-03: 3 ofertas × 2 repeticiones, sin fallos forzados | `gemini-decision-1` (Gemini) |
| [`comparacion_modelos/`](./comparacion_modelos) | 35 ejecuciones del 2026-12-04 con `cvertidor run --auto`: 10 planificadas (hilos `matriz2-`), 19 de un ciclo anterior detenido (hilos `matriz-`, solo Gemini) y 6 de verificación después de los cambios (hilos `matriz3-`) | `gemini-decision-1` (Gemini) |

Los dos benchmarks usan el CV ficticio `samples/cv_sebastian_navarro.txt`. Ofertas: `banco_es` (Data Engineer, banco, español), `data_en` (Data Engineer, inglés) y `chef_es` (oferta ajena al perfil).

Reproducir las tablas:

```bash
uv run cvertidor metrics --bench docs/evidencia/ep3/benchmark
uv run cvertidor metrics --bench docs/evidencia/ep3/benchmark_gemini_decision
uv run cvertidor metrics --log docs/evidencia/ep3/comparacion_modelos/audit.jsonl
```

Ambas carpetas se revisaron con `find_personal_data`: sin correos, teléfonos, RUT, URL ni el nombre del candidato. El único hallazgo en `benchmark_gemini_decision/audit.jsonl` fue un falso positivo: la cobertura `0.7777777777777778` coincide con el patrón de teléfono. En `comparacion_modelos/audit.jsonl` los hallazgos son del mismo tipo: 9 valores de cobertura (por ejemplo `0.8333333333333334`).

## 1. Métricas medidas

### Latencia de extremo a extremo (s)

| Benchmark | Grupo | n | p50 | p95 | máx. |
|---|---|---|---|---|---|
| `benchmark` | total | 26 | 25,71 | 122,24 | 290,25 |
| `benchmark` | frío | 3 | 80,47 | 269,27 | 290,25 |
| `benchmark` | memoria | 23 | 25,61 | 101,57 | 128,86 |
| `benchmark_gemini_decision` | total | 6 | 12,54 | 43,60 | 52,55 |
| `benchmark_gemini_decision` | frío | 3 | 16,73 | 48,97 | 52,55 |
| `benchmark_gemini_decision` | memoria | 3 | 7,40 | 9,06 | 9,24 |

### Latencia por nodo, `benchmark` (s)

| Nodo | n | p50 | p95 | máx. |
|---|---|---|---|---|
| `ingest_cv` | 3 | 28,17 | 255,66 | 280,94 |
| `analyze_job` | 3 | 54,14 | 224,71 | 243,67 |
| `generate` | 27 | 14,01 | 94,17 | 125,20 |
| `retrieve` | 29 | 2,03 | 2,46 | 2,65 |
| `render_and_save` | 14 | 0,97 | 1,04 | 1,05 |
| `plan` | 25 | 0,57 | 1,07 | 1,08 |
| `validate` | 17 | 0,40 | 0,71 | 0,72 |
| `load_memory` | 26 | 0,13 | 0,14 | 0,14 |
| `index_cv` | 25 | 0,07 | 0,09 | 0,10 |

### Recursos

| Métrica | `benchmark` | `benchmark_gemini_decision` |
|---|---|---|
| Tokens por ejecución, p50 / máx. | 5.298 / 9.823 | 6.070 / 14.921 |
| Llamadas a modelos por ejecución, p50 / máx. | 2 / 4 | 3 / 7 |
| CPU por ejecución (s), p50 / máx. | 0,23 / 0,80 | 0,59 / 1,19 |
| Memoria máxima del proceso | 203 MB | 187 MB |
| Costo | sin `MODEL_PRICES` (nivel gratuito) | sin `MODEL_PRICES` (nivel gratuito) |

Tokens por nodo:

| Nodo | `benchmark` llamadas | entrada | salida | `benchmark_gemini_decision` llamadas | entrada | salida |
|---|---|---|---|---|---|---|
| `ingest_cv` | 3 | 5.346 | 5.304 | 3 | 5.346 | 5.292 |
| `analyze_job` | 2 | 938 | 134 | 3 | 1.321 | 372 |
| `generate` | 17 | 31.613 | 10.954 | 7 | 13.486 | 4.279 |
| `validate` | 14 | 42.752 | 0 | 7 | 10.892 | 0 |
| `judge` | 0 | 0 | 0 | 1 | 1.830 | 269 |

### Errores

| Métrica | `benchmark` | `benchmark_gemini_decision` |
|---|---|---|
| Nodos con error | 10 de 170 (6 %) | 0 de 53 |
| Ejecuciones con error | 10 de 26 (38 %) | 0 de 6 |
| Categoría | `unavailable` 11 (10 con error y 1 recuperado) | — |
| Por nodo | `generate` 10, `analyze_job` 1 | — |
| Fallos de modelos (incluye los resueltos por el respaldo) | 11: `gemini-3.1-flash-lite` 503 × 7, `gemini-3-flash-preview` 503 × 1, `gemini-3-flash-preview` 429 × 3 | 0 |
| Cupo diario agotado | 3 (`gemini-3-flash-preview`) | 0 |

### Calidad y consistencia

| Métrica | `benchmark` | `benchmark_gemini_decision` |
|---|---|---|
| Resultados | saved 14, error 10, discarded 1, unknown 1 | saved 6 |
| Aprobado al primer intento | 81 % | 83 % |
| Aprobado al final | 88 % | 100 % |
| Rechazo por chequeos deterministas | 18 % de las validaciones | 0 % |
| Escalación a una persona | 4 % (1 ejecución) | 0 % |
| Reintentos de recuperación | 15 % | 33 % |
| `inventa_datos` p50 / máx. | 0,006 / 0,026 | 0,052 / 0,110 |
| `omite_requisitos` p50 / máx. | 0,007 / 0,043 | 0,086 / 0,355 |

Consistencia por escenario (Jaccard promedio entre pares de salidas; 1 = idénticas):

| Benchmark | Escenario | Salidas | Habilidades | Cargos | Responsabilidades | Estabilidad del veredicto |
|---|---|---|---|---|---|---|
| `benchmark` | `banco_es` | 5 | 0,87 | 1,00 | 0,55 | 100 % |
| `benchmark` | `data_en` | 5 | 0,90 | 1,00 | 1,00 | 100 % |
| `benchmark` | `chef_es` | 3 de 5 | 0,64 | 1,00 | 0,25 | 60 % |
| `benchmark_gemini_decision` | `banco_es` | 2 | 0,77 | 1,00 | 0,11 | 100 % |
| `benchmark_gemini_decision` | `data_en` | 2 | 1,00 | 1,00 | 0,43 | 100 % |
| `benchmark_gemini_decision` | `chef_es` | 2 | 0,78 | 1,00 | 0,27 | 100 % |

### Comparación de perfiles de modelos (`comparacion_modelos`)

Ejecuciones planificadas (hilos `matriz2-`): cada CV de `samples/` con la oferta para la que se escribió, en tres perfiles de modelos de chat (extracción, generación y juez). Embeddings (`gemini-embedding-2`) y modelo de decisión (`gemini-decision-1`) iguales en los tres. Cada ejecución volvió a extraer el CV y la oferta (`--reprocesar`).

| Perfil | Modelos de chat |
|---|---|
| Gemini | `gemini-3.1-flash-lite`, respaldo `gemini-3-flash-preview` |
| OpenRouter | `nemotron-3.5-super-vl:free` (extracción y generación), `nemotron-3-ultra-550b-a55b:free` (juez), respaldos `gemma-4-31b-it:free` y `nemotron-3-ultra` |
| Kostra | `deepseek-v4.1-flash-1017`, respaldo `gemini-3.1-flash-lite` |

| Perfil | CV – oferta | Resultado | Veredicto (fuente, intentos) | s | Tokens entrada / salida | Costo USD | run_id |
|---|---|---|---|---|---|---|---|
| Gemini | Valentina – práctica TI | error 503 en `ingest_cv` | — | 39,5 | 657 / 170 | — | `b3ea114a7ea4` |
| Gemini | Matías – full stack junior | error `rate_limit` de embeddings en `retrieve` | — | 14,8 | 2.177 / 1.333 | — | `650c325586b8` |
| Gemini | Daniel – Android senior (inglés) | guardado | aprobado (juez, 1) | 86,3 | 6.957 / 2.243 | — | `a333c7af3f03` |
| OpenRouter | Valentina – práctica TI | pausado | rechazado (juez, 3) | 111,2 | 18.372 / 3.862 | — | `8a7a36ada6a6` |
| OpenRouter | Matías – full stack junior | guardado | aprobado (modelo de decisión, 1) | 27,3 | 10.145 / 2.219 | — | `5f1f74651754` |
| OpenRouter | Daniel – Android senior (inglés) | pausado | rechazado (chequeos, 3) | 126,1 | 20.341 / 5.198 | — | `0af43f5e5b3d` |
| OpenRouter | Sebastián – banco | guardado | aprobado (modelo de decisión, 1) | 44,3 | 9.905 / 2.549 | — | `3bf5ea1dd977` |
| Kostra | Valentina – práctica TI | guardado | aprobado (juez, 1) | 42,7 | 9.316 / 2.044 | 0,0035 | `47d9290d1907` |
| Kostra | Matías – full stack junior | guardado | aprobado (modelo de decisión, 1) | 30,4 | 9.983 / 2.426 | 0,0038 | `b0bb3025bd94` |
| Kostra | Daniel – Android senior (inglés) | pausado | dudoso (juez sin respuesta, 1) | 185,0 | 9.131 / 2.222 | 0,0035 | `99f0a85a399d` |

El costo solo se calcula con precio en `MODEL_PRICES`; los modelos de Gemini y de OpenRouter usados no lo tenían. Mientras corrían las ejecuciones de Gemini de este grupo, el ciclo anterior (hilos `matriz-`) seguía ejecutándose en paralelo contra los mismos modelos de Gemini.

Ejecuciones de verificación después de los cambios de A12–A16 (hilos `matriz3-`, mismos perfiles):

| Perfil | CV – oferta | Resultado | Lo que muestra el registro | s | Costo USD | run_id |
|---|---|---|---|---|---|---|
| Gemini | Valentina – data engineer (inglés) | error 503 | `gemini-3.1-flash-lite` 503 y `gemini-3-flash-preview` sin cupo diario | 154 | — | `d0192947cfec` |
| Gemini | Matías – Android senior (inglés) | error 503 | igual que la anterior | 26 | — | `c262a31ad456` |
| Kostra | Valentina – práctica TI | guardado, aprobado (modelo de decisión, 1) | `generate` con 4 proyectos en el borrador; 3.523 tokens de entrada (3.131 en `47d9290d1907`) | 24,8 | 0,0035 | `1df84e711183` |
| Kostra | Daniel – Android senior (inglés) | guardado, aprobado (modelo de decisión, 3) | el juez respondió con 2.155 tokens de salida y rechazó el intento 1; en el intento 2 se recortaron 2 viñetas | 60,7 | 0,0089 | `95410baf450f` |
| OpenRouter | Daniel – Android senior (inglés) | error | cupo diario agotado en los modelos configurados | 21 | — | `9013e7750975` |
| Gemini | Sebastián – banco | error | cupo diario agotado en los modelos configurados | 31 | — | `a09a8119d899` |

Las 19 ejecuciones del ciclo anterior cruzan los CV de Sebastián, Valentina y Matías con las 6 ofertas de `samples/`, solo con el perfil Gemini: 7 guardadas, 6 pausadas, 4 con error y 2 sin resumen (`04ddc38df40e` y `fbfb49b459a3`, detenidas a mano).

## 2. Anomalías localizadas en los registros

| # | Hecho | Dónde (run_id) |
|---|---|---|
| A1 | Ejecución en frío de 290 s: `ingest_cv` 280,9 s y `analyze_job` 243,7 s (corren en paralelo). El evento no registra fallos de modelo. | `d35cc72d157a` (`banco_es`, rep. 1) |
| A2 | 10 ejecuciones terminaron con error 503 (`unavailable`) de Gemini en `generate`: 2 de `chef_es` y 8 intentos de los casos forzados antes de completarse. | `ddcaabdc20dd`, `381ee281f6bb`, `e5c37293736a`, `d157cc6dc9a5`, `73bd8318c22b`, `b8de68e8b62b`, `0e4fefa9606f`, `c154b585b84d`, `13c6e295a74b`, `15aa8b9aefd2` |
| A3 | El respaldo `gemini-3-flash-preview` agotó su cupo diario (429 "per day") durante los casos forzados; desde entonces la cadena no tenía respaldo disponible. | `c154b585b84d`, `13c6e295a74b`, `15aa8b9aefd2` |
| A4 | `15aa8b9aefd2`: `gemini-3.1-flash-lite` respondió 503 en 4 intentos seguidos (3 reintentos con espera) con el respaldo sin cupo. | `15aa8b9aefd2` |
| A5 | Ejecución sin `run_summary` ni fila en `runs.jsonl` (interrumpida a mano durante una ejecución que no mostraba progreso); aparece como `unknown`. | `1336836d6223` |
| A6 | `generate` con 89–125 s en ejecuciones con memoria (la mediana del nodo es 14 s). | `af828b734e43`, `beebe48f8f0b`, `e5c37293736a` |
| A7 | La estabilidad del veredicto de `chef_es` (60 %) cuenta las 2 ejecuciones con error como un veredicto distinto. | escenario `chef_es` de `benchmark` |
| A8 | `validate` fue el nodo con más tokens de entrada en `benchmark` (42.752, unos 3.054 por llamada), por encima de `generate` (31.613). | nodo `validate` |
| A9 | Con Gemini Decision 1, un borrador de `chef_es` obtuvo `inventa_datos` 0,28 (entre los umbrales 0,15 y 0,65): pasó al juez, que lo rechazó; el segundo borrador se aprobó con 0,10. | `a7e236f5af47` |
| A10 | Con Gemini Decision 1, `omite_requisitos` de `data_en` fue 0,355 en ambas repeticiones (umbral de aprobación 0,4; de rechazo 0,65); ambas se aprobaron. | `7ce6d770a583`, `db1010159b73` |
| A11 | `comparacion_modelos`: 18 fallos 503 de modelos de Gemini (14 de `gemini-3.1-flash-lite`, 4 de `gemini-3-flash-preview`) y 5 de cupo diario de `gemini-3-flash-preview`. 6 ejecuciones terminaron con error: 5 por 503 y 1 por `rate_limit` de embeddings. | `5f7740aeaa5f`, `b3ea114a7ea4`, `530b02c7060e`, `1401e758fefe`, `2ddd4a8821b8`, `650c325586b8` |
| A12 | Oferta en inglés con CV en español: el modelo omitió toda la experiencia y la educación, el código las copió del CV original sin traducir y el chequeo de idioma rechazó el borrador en cada intento. | `8ac83d9fda84`, `52dfceb6bd0a`, `7da1aaf0cd94` |
| A13 | Oferta en inglés con un CV con proyectos: los nombres de los proyectos (y en `6db5833cfe8e` dos certificaciones) llegaron traducidos y los chequeos los rechazaron por no estar en el CV original. | `6db5833cfe8e`, `eced32c0d8fe` |
| A14 | Valentina – práctica TI con OpenRouter: la recuperación entregó 2 fragmentos (ambos de su único cargo, 0 de proyectos). El juez rechazó los 3 borradores por listar habilidades que no estaban en ese contexto. | `8a7a36ada6a6` |
| A15 | El juez con `deepseek-v4.1-flash-1017` devolvió una salida vacía (`finish_reason=length`); su respaldo `gemini-3.1-flash-lite` respondió 503 tras 135,5 s. El nodo `judge` duró 157,3 s y la ejecución pasó a una persona. | `99f0a85a399d` |
| A16 | Con `nemotron-3.5-super-vl:free`, un cargo del borrador tuvo 10 responsabilidades (máximo 4) en los intentos 1 y 3; el juez rechazó el intento 2. | `0af43f5e5b3d` |

### Casos forzados

| Caso | run_id | Lo que muestra el registro |
|---|---|---|
| `falla_inventa` | `a7a6e8ce28aa` | Primer borrador con la habilidad "Kubernetes": los chequeos deterministas lo rechazan (`source: checks`); el segundo intento se aprueba con el modelo de decisión. |
| `falla_modelo` | `2319b42d8ba6` | Mismo rechazo; el modelo falla (503 forzado) en el reintento, se conserva el borrador y se escala a una persona; la política del benchmark responde "descartar". |

## 3. Cambios aplicados a partir de los datos

| Cambio | Hechos relacionados | Commit |
|---|---|---|
| Límite de llamadas por minuto por modelo (`MODEL_RPM`), omisión de modelos sin cupo diario y reintento con espera cuando no quedan respaldos | A2, A3, A4 | `bbaf7ff` |
| Progreso por consola y aviso de cada fallo de modelo | A5 | `bbaf7ff` |
| Modelo de decisión `gemini-decision-1` por REST | A8 | `7fee570` |
| Presupuesto de tokens por ejecución (`MAX_TOKENS_PER_RUN`, 30.000) | Máximo medido en los benchmarks: 14.921 tokens (`a7e236f5af47`) | `7c5a272` |
| Emparejar cargo y fechas por cargo, no solo por empresa | Ejecución de prueba con Kostra (fuera de estas carpetas): un CV con varios proyectos en la misma institución, extraídos como cargos, se rechazó en 3 intentos porque cargo y fechas se tomaban del último cargo de la empresa | sin commit |
| Sección de proyectos (`projects`) separada de la experiencia laboral | Ejecución de prueba con Kostra (fuera de estas carpetas): el requisito "aplicación web completa", demostrado solo en un proyecto, figuraba como ausente; en `comparacion_modelos` ya no figura (`b0bb3025bd94`, `5f1f74651754`) | sin commit |
| Fechas comparadas con los meses y "Presente" en español al emparejar cargos, proyectos y certificaciones; nombres de proyectos y certificaciones restaurados desde el CV original | A13 | sin commit |
| El chequeo de idioma no cuenta el texto que el código copió del CV original sin traducir | A12 | sin commit |
| CV con más proyectos que cargos: todos sus proyectos y sus habilidades van al contexto de la generación | A14; después: `1df84e711183` | sin commit |
| `max_tokens` del rol `escalation` (juez) de 2.048 a 4.096 | A15; después: `95410baf450f` | sin commit |
| Recorte a 4 viñetas por cargo o proyecto en vez de rechazar, salvo con correcciones de una persona | A16; después: `95410baf450f` | sin commit |

Antes y después del modelo de decisión (solo las ofertas normales):

| | Span (`benchmark`, 13 validaciones) | Gemini Decision 1 (`benchmark_gemini_decision`, 7 validaciones) |
|---|---|---|
| Duración de `validate`, p50 / máx. | 0,45 s / 0,72 s | 0,96 s / 0,99 s |
| Tokens de entrada por decisión (media) | 3.067 | 1.556 |
| Veredictos | 13 aprobados | 6 aprobados, 1 dudoso (→ juez) |
| Errores del modelo de decisión | 0 | 0 |

Las dos mediciones se hicieron en días distintos, con distinta disponibilidad de los modelos de chat y distinto número de ejecuciones (15 frente a 6).

## 4. Interpretación `[COMPLETAR POR EL EQUIPO]`

<!-- Qué indican las anomalías A1–A10, cuáles son cuellos de botella y cuáles son fallos externos. -->

## 5. Recomendaciones y escalabilidad `[COMPLETAR POR EL EQUIPO]`

<!-- Mejoras propuestas a partir de los datos y cómo escalaría el sistema. -->

## 6. Ética y privacidad `[COMPLETAR POR EL EQUIPO]`

<!-- Argumento sobre el tratamiento de datos personales en registros y trazas (ver README, sección Privacidad). -->

## 7. Reflexiones individuales `[COMPLETAR POR EL EQUIPO]`
