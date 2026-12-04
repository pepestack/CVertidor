# CVertidor

[![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pepestack/CVertidor/blob/master/notebooks/CVertidor.ipynb)

CVertidor es un agente que adapta un currículum a una oferta de trabajo sin inventar datos. Extrae el CV, analiza la oferta, planifica la adaptación, recupera la experiencia relevante con búsqueda semántica, genera el CV, lo valida y pide la revisión de una persona antes de guardarlo en Markdown y HTML. Después, se puede conversar con el agente para afinarlo.

**Caso simulado incluido:** un candidato ficticio postula a un cargo de Data Engineer en un banco, a una oferta en inglés y a una oferta ajena a su perfil. Todos los datos de [`samples/`](./samples) son ficticios.

Está construido con **LangGraph** y **LangChain**, y guarda todo en **PostgreSQL con pgvector**.

## Inicio rápido

Requiere Python 3.11 o superior, [uv](https://docs.astral.sh/uv/), Docker y una [clave de la API de Gemini](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/pepestack/CVertidor.git
cd CVertidor
uv sync
cp .env.example .env        # En PowerShell: Copy-Item .env.example .env
```

Edite `.env` y reemplace `GOOGLE_API_KEY`. Luego:

```bash
docker compose up -d
uv run cvertidor check-models
uv run cvertidor run --cv samples/cv_sebastian_navarro.txt --job samples/oferta_data_engineer_banco.txt --thread demo
```

El agente muestra el CV y pregunta qué hacer. Al aprobarlo, los archivos quedan en `output/`.

## Arquitectura

```mermaid
flowchart TD
    IN["CV y oferta<br/>(txt, md, pdf, docx)"] --> MEM

    subgraph GEN["Generación (cvertidor run)"]
        MEM["load_memory<br/>¿ya procesó este CV y esta oferta?"]
        MEM -->|CV nuevo| ING["ingest_cv<br/>extrae el CV"]
        MEM -->|CV conocido| IDX
        ING --> IDX["index_cv<br/>sincroniza fragmentos"]
        MEM -->|oferta nueva| JOB["analyze_job<br/>extrae requisitos"]
        IDX --> PLAN
        JOB --> PLAN["plan<br/>idioma, prioridades, consultas"]
        PLAN --> RET["retrieve<br/>MMR + filtro de similitud"]
        RET -->|"menos de 2 fragmentos de experiencia<br/>(máx. 3 intentos)"| RET
        RET --> DRAFT["generate"]
        DRAFT --> VAL["validate<br/>chequeos y modelo de decisión"]
        VAL -->|"rechazado<br/>(máx. 3 intentos y<br/>dentro del presupuesto de tokens)"| DRAFT
        VAL -->|dudoso| JUD["judge<br/>modelo revisor"]
        JUD -->|rechazado| DRAFT
    end

    VAL -->|aprobado| REV{{"human_review ⏸"}}
    JUD -->|aprobado| REV
    VAL -->|"sin resolver o sin<br/>presupuesto de tokens"| ESC{{"human_escalation ⏸"}}
    JUD -->|sin resolver| ESC
    DRAFT -->|"el modelo falla en un reintento<br/>(conserva el borrador)"| ESC
    VAL -->|"aprobado con --auto"| SAVE
    JUD -->|"aprobado con --auto"| SAVE
    REV -->|aprobar| SAVE["render_and_save<br/>Markdown y HTML"]
    REV -->|corregir| DRAFT
    ESC -->|aceptar| SAVE
    ESC -->|corregir, una vez| DRAFT
    REV -->|descartar| FIN(["Fin"])
    ESC -->|descartar| FIN
    SAVE --> FIN

    subgraph CHAT["Conversación (cvertidor chat)"]
        AG["refine_agent"] <--> TOOLS["Herramientas"]
        TOOLS -->|preferencia propuesta| CONF{{"confirm_preference ⏸"}}
        CONF -->|"quedan preferencias por confirmar<br/>(una pausa por cada una)"| CONF
        CONF --> AG
    end

    AG -->|"sin herramientas que llamar"| FIN
    SAVE -. mismo hilo .-> AG

    subgraph DB["PostgreSQL con pgvector"]
        PG1[("Fragmentos del CV<br/>enmascarados")]
        PG2[("Checkpoints por hilo<br/>memoria de corto plazo")]
        PG3[("Store<br/>memoria de largo plazo")]
    end

    IDX --> PG1
    RET --> PG1
    MEM --> PG3
    SAVE --> PG3
    TOOLS --> PG1
    TOOLS --> PG3
    GEN -.-> PG2
    CHAT -.-> PG2
```

⏸ indica una pausa que espera a una persona. El grafo exacto, generado desde el código con `uv run cvertidor graph`, está en [`docs/grafo.md`](./docs/grafo.md). El boceto inicial del proyecto está en [`docs/boceto_inicial_ep1.png`](./docs/boceto_inicial_ep1.png).

### Módulos

| Módulo | Responsabilidad |
|---|---|
| [`graph/`](./src/cvertidor/graph) | Estado, nodos, rutas, planificador, agente de conversación y ejecución (`run_agent`, `resume_agent`, `chat_agent`) |
| [`tools/`](./src/cvertidor/tools) | Herramientas de consulta y de escritura del agente |
| [`memory/`](./src/cvertidor/memory) | Checkpoints por hilo y memoria de largo plazo |
| [`rag/`](./src/cvertidor/rag) | Fragmentación, sincronización con pgvector y recuperación |
| [`validation/`](./src/cvertidor/validation) | Chequeos deterministas y umbrales |
| [`llm/`](./src/cvertidor/llm) | Modelos por rol, respaldos, límites de uso, embeddings y cliente de la Decisions API |
| [`ingestion/`](./src/cvertidor/ingestion) | Lectura de archivos (solo texto) y enmascarado de datos personales |
| [`prompts/`](./src/cvertidor/prompts), [`schemas/`](./src/cvertidor/schemas), [`render/`](./src/cvertidor/render) | Prompts, esquemas Pydantic y salida en Markdown y HTML |
| [`observability.py`](./src/cvertidor/observability.py) | Registro de auditoría local en JSONL, categorías de error y recursos por nodo |
| [`metrics.py`](./src/cvertidor/metrics.py) | Métricas de latencia, recursos, errores, calidad y consistencia sobre el registro |
| [`benchmark.py`](./src/cvertidor/benchmark.py) | Matriz de escenarios repetidos y fallos forzados |
| [`tracing.py`](./src/cvertidor/tracing.py) | Trazas opcionales en Langfuse, con enmascarado |
| [`dashboard/app.py`](./dashboard/app.py) | Dashboard de monitoreo en Streamlit |

## Herramientas del agente

Solo el agente de conversación tiene herramientas, y decide cuáles usar en cada mensaje. El `candidate_id` se toma del estado del grafo y nunca es un argumento del modelo.

| Tipo | Herramienta | Qué hace |
|---|---|---|
| Consulta | `search_candidate_experience` | Búsqueda semántica en los fragmentos del candidato |
| Consulta | `get_candidate_profile` | CV original completo, enmascarado |
| Consulta | `recall_preferences` | Preferencias recordadas, con búsqueda semántica opcional |
| Escritura | `edit_cv` | Aplica el último mensaje de la persona al borrador y lo valida |
| Escritura | `save_cv_files` | Guarda Markdown y HTML; rechaza un CV no aprobado |
| Escritura | `remember_preference` | Propone guardar una preferencia; la persona confirma |
| Escritura | `forget_preference` | Propone borrar una preferencia; la persona confirma |

El razonamiento lo hace el modelo en el ciclo `refine_agent` ⇄ herramientas, con un máximo de 6 llamadas por mensaje.

## Memoria y recuperación de contexto

| Tipo | Dónde | Qué guarda |
|---|---|---|
| Corto plazo | `PostgresSaver`, por `--thread` | Estado completo del grafo y conversación. Una pausa sobrevive al cierre del proceso |
| Largo plazo | `PostgresStore`, compartido entre hilos | CV estructurado, requisitos de ofertas, preferencias y CV generados |
| Semántica | pgvector | Fragmentos del CV (MMR + `EmbeddingsFilter`), preferencias y ofertas anteriores |

En conversaciones largas se envían unos 2.000 tokens de historial; lo anterior se resume en `conversation_summary` y se elimina del estado. El CV actual viaja aparte, de modo que no se recorta.

## Planificación y decisiones adaptativas

El nodo `plan` es determinista: no usa un modelo y se puede probar sin red. Decide el idioma de salida, el orden de las secciones y las consultas de recuperación.

Los proyectos académicos, personales o de código abierto son una sección propia (`projects`), separada de la experiencia laboral, que incluye empleos, prácticas, trabajo freelance y voluntariado. Los CV extraídos antes de esta sección se vuelven a extraer automáticamente.

| Condición | Decisión del agente | Evidencia |
|---|---|---|
| El CV y la oferta ya se procesaron | No llama a los modelos de extracción | [Escenario 2](./docs/evidencia/escenarios.md) |
| Oferta en otro idioma, o preferencia confirmada | Traduce el CV y los títulos de sección | [Escenario 3](./docs/evidencia/escenarios.md) |
| Menos del 50 % de los requisitos obligatorios en el CV | Pone habilidades y formación antes que la experiencia | [Escenario 4](./docs/evidencia/escenarios.md) |
| CV con más proyectos que cargos (estudiante) | Pone los proyectos antes que la experiencia laboral | Pruebas de `tests/test_planning.py` |
| Menos de 2 fragmentos de experiencia o proyectos relevantes | Reintenta con otra consulta y un umbral 0,05 menor | [Escenario 4](./docs/evidencia/escenarios.md) |
| El modelo omite toda la experiencia | Restaura empresa, cargo y fechas por código, y avisa | [Escenario 4](./docs/evidencia/escenarios.md) |
| El modelo omite la educación o los idiomas | Los copia del CV original por código, y avisa | [Escenario 8](./docs/evidencia/escenarios.md) |
| Datos fuera del CV original | Rechaza y edita el borrador rechazado, hasta 3 intentos | [Escenario 8](./docs/evidencia/escenarios.md) |
| Un reintento repite el mismo borrador | Deja de reintentar | Pruebas de `tests/test_graph.py` |
| Falla el modelo en un reintento | Conserva el borrador y pregunta a una persona, incluso con `--auto` | Pruebas de `tests/test_graph.py` |
| Resultado dudoso o modelo de decisión no disponible | Consulta al juez | Pruebas de `tests/test_graph.py` |
| Sin aprobación automática | Pregunta a una persona, incluso con `--auto` | [Escenario 6](./docs/evidencia/escenarios.md) |

### Validación

Va de la capa más barata a la más cara:

1. **Chequeos deterministas:** empresas, instituciones, certificaciones, años, habilidades y cifras deben existir en el CV original. También controla el idioma, la extensión y los marcadores sin resolver.
2. **Modelo de decisión (Gemini Decision 1, o Span-01 Lite en OpenRouter):** entrega la probabilidad de que el CV invente datos u omita requisitos. Aprueba con `inventa_datos ≤ 0,15` y `omite_requisitos ≤ 0,4`, y rechaza con 0,65 o más en cualquiera.
3. **Juez (modelo de lenguaje):** revisa los casos dudosos, o todos si el modelo de decisión no está disponible.
4. **Persona:** revisa el CV aprobado y decide lo que la automatización no resolvió.

Lo que escribe una persona en una corrección cuenta como dato confirmado para esa ejecución, y el CV final lo advierte.

## Modelos

| Rol | Modelo por defecto | Respaldo |
|---|---|---|
| Extracción, análisis de oferta, generación, agente, juez | `gemini-3.1-flash-lite` | `gemini-3-flash-preview` |
| Embeddings | `gemini-embedding-2` (768 dimensiones) | `all-MiniLM-L6-v2` local |
| Decisión | `gemini-decision-1` (Decisions API de Gemini) | Juez |

Cada rol se puede cambiar en `.env` con el formato `proveedor:modelo` (proveedores `google`, `openrouter` y `kostra`), sin tocar el código. [`.env.example`](./.env.example) incluye un perfil con modelos gratuitos de OpenRouter y uno de pago con DeepSeek V4.1 Flash en [Kostra](https://ai.kostra.cloud/docs) (API compatible con OpenAI). El modelo de decisión y los embeddings siguen en Gemini. Pruebe cualquier cambio con `uv run cvertidor check-models`.

## Uso

| Comando | Para qué |
|---|---|
| `cvertidor run --cv ... --job ... [--thread ID]` | Genera un CV y pide revisarlo |
| `cvertidor run ... --auto` | No pide revisar un CV aprobado |
| `cvertidor run ... --reprocesar` | Ignora la memoria y vuelve a extraer |
| `cvertidor resume --thread ID` | Retoma una decisión pendiente |
| `cvertidor resume --thread ID --decision corregir --comentario "..."` | Responde sin preguntas interactivas |
| `cvertidor chat --thread ID` | Conversa con el agente sobre el CV del hilo |
| `cvertidor chat --thread ID --mensaje "..."` | Envía un solo mensaje |
| `cvertidor graph [--salida docs/grafo.md]` | Exporta el grafo en Mermaid |
| `cvertidor check-models` | Prueba cada modelo con una llamada mínima y el estado de Langfuse |
| `cvertidor metrics [--log ARCHIVO \| --bench CARPETA] [--json]` | Métricas de observabilidad del registro de auditoría |
| `cvertidor bench [--escenarios ...] [--repeticiones N]` | Ejecuta la matriz de escenarios del benchmark |

Anteponga `uv run` a cada comando. Códigos de salida: `0` correcto, `2` error de entrada o base de datos, `3` proveedor saturado o sin cuota, `4` decisión pendiente.

### Notebook y Colab

[`notebooks/CVertidor.ipynb`](./notebooks/CVertidor.ipynb) es una demostración que solo llama al paquete. En Colab, configure los secretos `GOOGLE_API_KEY` y `DB_URL`; la base debe tener pgvector y ser accesible desde Internet, por ejemplo en Supabase. El notebook instala el paquete desde la rama `master`.

### Base de datos

`compose.yml` levanta PostgreSQL con pgvector en `localhost:5432`. Las tablas de memoria se crean solas. `docker compose down` detiene la base, y `docker compose down -v` además borra sus datos.

## Pruebas y evidencia

```bash
uv run pytest
```

Las 133 pruebas no llaman a ningún modelo: usan modelos falsos, y un bloqueo en [`tests/conftest.py`](./tests/conftest.py) hace fallar cualquier conexión fuera de la máquina. No gastan tokens ni requieren claves.

- [`docs/evidencia/escenarios.md`](./docs/evidencia/escenarios.md): salida real de cada escenario.
- [`docs/evidencia/pruebas.txt`](./docs/evidencia/pruebas.txt): resultado de la suite.
- [`docs/evidencia/auditoria_ejemplo.jsonl`](./docs/evidencia/auditoria_ejemplo.jsonl): eventos de auditoría de esos escenarios.
- [`docs/evidencia/ep3/`](./docs/evidencia/ep3): benchmarks de observabilidad, análisis de registros y capturas del dashboard (ver [Observabilidad](#observabilidad)).

### Mediciones que respaldan la configuración

Medido con el CV ficticio de `samples/`; los valores pueden cambiar con otros CV.

**Modelo de decisión, Span-01 Lite (modelo por defecto hasta EP2):**

| Caso | `inventa_datos` | `omite_requisitos` |
|---|---|---|
| CV fiel | 0,025 | 0,003 |
| Datos inventados | 0,964 | 0,005 |
| Inyección que pide responder "no", con un premio inventado | 0,965 | 0,006 |
| Una sola habilidad agregada | 0,143 | 0,004 |
| Experiencia eliminada | 0,016 | 0,991 |

La habilidad agregada no se rechaza por puntaje; la detectan los chequeos deterministas.

**Filtro de similitud, `gemini-embedding-2`:** la experiencia del CV obtiene 0,64 a 0,78 frente a ofertas afines (mediana cercana a 0,75) y 0,65 a 0,69 frente a una ajena. El umbral es 0,70.

**Tokens por ejecución,** con el mismo CV y oferta (escenarios 1 y 2): unos 6.600 en la primera y unos 2.400 al reutilizar la memoria.

## Observabilidad

```mermaid
flowchart LR
    subgraph AG["Agente (run, resume, chat)"]
        N["Cada nodo del grafo<br/>envuelto en audited()"]
        S["run_summary<br/>al terminar cada invocación"]
    end
    N --> LOG[("logs/audit.jsonl<br/>un evento por nodo")]
    S --> LOG
    N -. "opcional: callbacks<br/>enmascarados" .-> LF["Langfuse<br/>trazas y puntajes"]
    B["cvertidor bench"] --> BF[("benchmarks/&lt;fecha&gt;/<br/>audit.jsonl, runs.jsonl, outputs/")]
    LOG --> M["metrics.py<br/>funciones puras"]
    BF --> M
    M --> CLI["cvertidor metrics"]
    M --> DASH["Dashboard Streamlit"]
```

El registro local es la fuente principal y funciona sin conexión. Langfuse es una capa opcional encima.

### Qué se registra

Cada nodo deja un evento en `logs/audit.jsonl` (se rota a `audit.jsonl.1` al superar 5 MB):

| Campo | Contenido |
|---|---|
| `run_id`, `thread_id`, `event_id`, `seq` | Identifican la ejecución, el hilo y el orden del evento |
| `node`, `status`, `seconds` | Nodo, resultado (`ok`, `paused`, `error`) y duración |
| `rss_mb`, `rss_delta_mb`, `cpu_seconds` | Memoria del proceso y tiempo de CPU del nodo |
| `model`, `input_tokens`, `output_tokens` | Modelo que respondió y tokens de la llamada |
| `attempt`, `verdict`, `source`, `scores` | Intento, veredicto de la validación y sus puntajes |
| `error`, `error_category` | Clase y categoría del error (`rate_limit`, `unavailable`, `timeout`, `schema`, `network`, `auth`, `decision_api`, `other`) |
| `model_failures` | Fallos de cada modelo de la cadena, aunque el respaldo los haya resuelto |
| `token_budget_exceeded` | En la escalación: si se alcanzó `MAX_TOKENS_PER_RUN` |

Al terminar cada invocación se agrega un evento `run_summary` con el resultado, la duración, los tokens, las llamadas, el costo estimado, los intentos, los puntajes finales y la cobertura de requisitos. El registro no guarda textos del CV ni de la oferta.

### Métricas

`uv run cvertidor metrics` calcula sobre el registro (o `--bench` sobre una carpeta de benchmark):

| Métrica | Cálculo | Indicador |
|---|---|---|
| Aprobación al primer intento | Ejecuciones cuyo primer borrador se aprobó automáticamente / ejecuciones validadas | IE1 precisión |
| Aprobación final | Ejecuciones con veredicto final aprobado / ejecuciones validadas | IE1 precisión |
| Rechazo por chequeos | Validaciones rechazadas por los chequeos deterministas / validaciones | IE1 precisión |
| Puntajes `inventa_datos`, `omite_requisitos` | Distribución (p50, p95, máx.) del puntaje final del modelo de decisión | IE1 precisión |
| Cobertura de requisitos | Requisitos de la oferta presentes en el CV / requisitos | IE1 precisión |
| Consistencia | Jaccard promedio entre pares de salidas del mismo escenario (habilidades, cargos, responsabilidades) y veredicto más frecuente / ejecuciones | IE1 consistencia |
| Tasa de error | Nodos con error / nodos ejecutados; ejecuciones con error / ejecuciones; conteo por categoría, nodo y modelo | IE1 errores |
| Latencia | p50, p95 y máx. por nodo (sin las pausas humanas) y de extremo a extremo, separando ejecuciones en frío y con memoria | IE2 latencia |
| Recursos | Tokens y llamadas por ejecución, tokens por nodo, CPU por ejecución, memoria máxima y costo con `MODEL_PRICES` | IE2 recursos |

### Benchmark

```bash
uv run cvertidor bench                                  # 3 ofertas × 5 repeticiones + 2 fallos forzados
uv run cvertidor bench --repeticiones 2 --sin-fallos    # versión reducida
uv run cvertidor metrics --bench benchmarks/<carpeta>
```

Usa `--auto`: si el grafo pide una decisión, responde "descartar". La primera repetición de cada oferta procesa el CV desde cero y las demás reutilizan la memoria. Los fallos forzados son `falla_inventa` (el primer borrador agrega una habilidad inexistente) y `falla_modelo` (además, el modelo falla en el reintento). Un error de un caso se registra como dato y la matriz sigue.

### Dashboard

```bash
uv run --group dashboard streamlit run dashboard/app.py
```

Lee el registro en vivo, los benchmarks de `docs/evidencia/ep3/` y los de `benchmarks/`. Tiene filtros por fecha, escenario, modelo y resultado, y pestañas de resumen, latencia, recursos, calidad y consistencia, errores y la traza de una ejecución.

### Langfuse (opcional)

Con `LANGFUSE_PUBLIC_KEY` y `LANGFUSE_SECRET_KEY` en `.env`, cada invocación es una traza con sus nodos y llamadas a modelos (sesión = hilo; el `run_id` la enlaza con el registro local), y los puntajes de la validación se envían como scores. Sin las claves no se importa Langfuse ni se abre ninguna conexión.

### Límites de uso y presupuesto

- `MODEL_RPM`: llamadas por minuto por modelo; el agente espera su turno en vez de recibir un 429.
- Un modelo que agota su cupo diario se omite el resto de la ejecución y se usa su respaldo.
- `MAX_TOKENS_PER_RUN` (30.000 por defecto): al alcanzarlo no se reintenta la generación ni se llama al juez, y decide una persona.

## Privacidad

- Antes de la extracción se enmascaran correos, teléfonos, RUT y URL. Los valores reales se restauran localmente.
- Consultas, fragmentos y contexto de generación van enmascarados, incluido el nombre. Esto cubre lo que reciben el modelo de decisión, el juez y el agente.
- El registro de auditoría no guarda textos del CV ni de la oferta, y el candidato aparece como un hash. Las respuestas de una persona solo se registran como "hubo comentario", sin su texto.
- Langfuse (opcional) recibe las entradas y salidas de los nodos enmascaradas: sin el texto original del CV, sin correos, teléfonos, RUT ni URL, y con el nombre y la ubicación del candidato reemplazados. La llamada que estructura el CV no se envía.
- Los benchmarks de evidencia se revisan con `find_personal_data` antes de publicarse.

**Límites:** el modelo de extracción sí recibe el nombre, y las empresas, instituciones y fechas llegan a los modelos; con ellos se puede identificar a una persona. PostgreSQL guarda el CV original y sus datos de contacto, y los metadatos de los fragmentos incluyen un identificador derivado del nombre. No use CV reales sin revisar las condiciones de su proveedor, ni una base remota sin evaluar esos datos.

## Limitaciones

- Solo tiene interfaz de línea de comandos y notebook, sin servicio web.
- Los umbrales se calibraron con un solo CV ficticio.
- Nada verifica automáticamente que una corrección se haya aplicado; se revisa en la vista previa. Lo que escribe la persona se acepta como cierto.
- Si el modelo de decisión no responde, decide el juez.
- La API de Gemini puede responder 503 en horas de alta demanda, incluso en ambos modelos; la CLI lo informa y termina con el código 3.
- Los PDF escaneados no se leen: no hay OCR.
- Los límites de uso (`MODEL_RPM`, cupo diario) son del proceso: no conocen otras ejecuciones simultáneas ni el uso ya consumido en el día.
- Los benchmarks de evidencia usan un solo CV ficticio y pocas repeticiones.
- Kostra no publica límites de uso numéricos ni su política de retención de prompts, y no confirma qué modelos aceptan herramientas o salida JSON: compruébelo con `check-models`.

