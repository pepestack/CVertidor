# CVertidor

[![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pepestack/CVertidor/blob/master/notebooks/CVertidor.ipynb)

CVertidor es un agente que adapta un currículum a una oferta de trabajo sin inventar datos. Extrae el CV, analiza la oferta, busca la experiencia relevante, genera el CV, lo valida y pide la revisión de una persona antes de guardarlo en Markdown y HTML. Después, se puede conversar con el agente para afinarlo.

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

El agente muestra el CV y pregunta qué hacer. Al aprobarlo, los archivos quedan en `output/`. En [`samples/`](./samples) hay más CV y ofertas para probar; todos sus datos son ficticios.

## Uso

Anteponga `uv run` a cada comando.

| Comando | Para qué |
|---|---|
| `cvertidor run --cv ... --job ... [--thread ID]` | Genera un CV y pide revisarlo. Lee `.txt`, `.md`, `.pdf` y `.docx` |
| `cvertidor run ... --auto` | No pide revisar un CV aprobado |
| `cvertidor run ... --reprocesar` | Ignora la memoria y vuelve a extraer el CV y la oferta |
| `cvertidor resume --thread ID` | Retoma una decisión pendiente |
| `cvertidor resume --thread ID --decision corregir --comentario "..."` | Responde sin preguntas interactivas |
| `cvertidor chat --thread ID [--mensaje "..."]` | Conversa con el agente sobre el CV del hilo |
| `cvertidor check-models` | Prueba cada modelo con una llamada mínima y el estado de Langfuse |
| `cvertidor graph [--salida grafo.md]` | Exporta el grafo exacto en Mermaid |

Códigos de salida: `0` correcto, `1` un rol sin modelos disponibles (`check-models`), `2` error de entrada, configuración o base de datos, `3` proveedor saturado o sin cuota, `4` decisión pendiente.

**Notebook:** [`notebooks/CVertidor.ipynb`](./notebooks/CVertidor.ipynb) muestra el mismo flujo paso a paso. En Colab, configure los secretos `GOOGLE_API_KEY` y `DB_URL`; la base debe tener pgvector y ser accesible desde Internet. El notebook instala el paquete desde la rama `master`.

**Base de datos:** `compose.yml` levanta PostgreSQL en `localhost:5432` y las tablas se crean solas. `docker compose down` la detiene; `docker compose down -v` además borra sus datos.

## Cómo funciona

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

⏸ indica una pausa que espera a una persona. La pausa sobrevive al cierre del proceso.

### Planificación

El nodo `plan` no usa un modelo. Decide el idioma de salida, el orden de las secciones y las consultas de búsqueda:

- Si la oferta está en otro idioma, o hay una preferencia de idioma guardada, traduce el CV.
- Si el CV cubre menos de la mitad de los requisitos obligatorios, pone habilidades y formación antes que la experiencia.
- Si hay más proyectos que cargos, como en el CV de un estudiante, pone los proyectos primero.

Si el modelo omite la experiencia, la educación o los idiomas, el agente los copia del CV original y lo avisa.

### Validación

Va de la capa más barata a la más cara:

1. **Chequeos deterministas:** empresas, instituciones, certificaciones, años, habilidades y cifras deben existir en el CV original. También controlan el idioma, la extensión y los marcadores sin resolver.
2. **Modelo de decisión:** entrega la probabilidad de que el CV invente datos u omita requisitos. Los umbrales están en [`validation/checks.py`](./src/cvertidor/validation/checks.py).
3. **Juez:** un modelo de lenguaje revisa los casos dudosos, o todos si el modelo de decisión no responde.
4. **Persona:** revisa el CV aprobado y decide lo que la automatización no resolvió, incluso con `--auto`.

Lo que una persona escribe en una corrección cuenta como dato confirmado, y el agente lo advierte al guardar el CV.

### Conversación y memoria

En `chat`, el agente elige entre estas herramientas, con un máximo de 6 rondas por mensaje:

- **Consulta:** `search_candidate_experience`, `get_candidate_profile` y `recall_preferences`.
- **Escritura:** `edit_cv`, `save_cv_files` (rechaza un CV no aprobado), `remember_preference` y `forget_preference`. Una persona confirma cada preferencia que se guarda o se borra.

Cada hilo (`--thread`) conserva su estado y su conversación. El CV estructurado, los requisitos de las ofertas, las preferencias y los CV generados se comparten entre hilos, así que un CV u oferta ya procesados no se vuelven a extraer.

## Modelos y configuración

| Rol | Modelo por defecto | Respaldo |
|---|---|---|
| Extracción, análisis de oferta, generación, agente y juez | `gemini-3.1-flash-lite` | `gemini-3-flash-preview` |
| Embeddings | `gemini-embedding-2` (768 dimensiones) | `all-MiniLM-L6-v2` local |
| Decisión | `gemini-decision-1` | Juez |

Cada rol se cambia en `.env` con el formato `proveedor:modelo`. Los roles de chat aceptan `google`, `openrouter` y `kostra`; los embeddings y el modelo de decisión, `google` y `openrouter`. [`.env.example`](./.env.example) incluye perfiles listos para OpenRouter (gratuito) y [Kostra](https://ai.kostra.cloud/docs) (de pago). Pruebe cualquier cambio con `cvertidor check-models`.

Límites de uso:

- `MODEL_RPM`: llamadas por minuto de cada modelo. El agente espera su turno en vez de recibir un 429.
- `MAX_TOKENS_PER_RUN` (30.000 por defecto): al alcanzarlo no se reintenta la generación ni se llama al juez, y decide una persona.
- Un modelo que agota su cupo diario se omite el resto de la ejecución y se usa su respaldo.

## Monitoreo

Cada nodo deja un evento en `logs/audit.jsonl` con su duración, modelo, tokens, recursos, veredicto y errores. Cada invocación agrega un resumen (`run_summary`). El archivo se rota al superar 5 MB.

```bash
uv run --group dashboard streamlit run dashboard/app.py
```

El dashboard lee ese registro y muestra latencia, recursos, calidad, errores y la traza de cada ejecución, con filtros por fecha, modelo y resultado. Para estimar costos, defina `MODEL_PRICES` en `.env`.

**Langfuse (opcional):** con `LANGFUSE_PUBLIC_KEY` y `LANGFUSE_SECRET_KEY`, cada invocación se envía además como una traza enmascarada. Sin las claves no se abre ninguna conexión.

## Privacidad

- Correos, teléfonos, RUT y URL se enmascaran antes de llegar a cualquier modelo, y se restauran localmente.
- El nombre solo lo recibe el modelo que extrae el CV; los demás ven un marcador. Las empresas, instituciones y fechas sí llegan a los modelos, y con ellas se puede identificar a una persona.
- El registro de auditoría no guarda textos del CV ni de la oferta, y el candidato aparece como un hash.
- Langfuse no recibe el texto original del CV ni la llamada que lo estructura.
- PostgreSQL guarda el CV original con sus datos de contacto.

No use CV reales sin revisar las condiciones de su proveedor, ni una base remota sin evaluar esos datos.

## Limitaciones

- Los umbrales de validación y de búsqueda se calibraron con un solo CV ficticio.
- Nada verifica automáticamente que una corrección se haya aplicado: revísela en la vista previa.
- Los PDF escaneados no se leen, porque no hay OCR.
- Los límites de uso son de cada proceso: no conocen otras ejecuciones simultáneas ni el uso previo del día.
- Con alta demanda, Gemini puede responder 503 en ambos modelos; la CLI lo informa y termina con el código 3.

## Desarrollo

```bash
uv run pytest
```

Las pruebas usan modelos falsos y bloquean toda conexión externa: no gastan tokens ni requieren claves.

| Módulo | Responsabilidad |
|---|---|
| [`cli.py`](./src/cvertidor/cli.py), [`config.py`](./src/cvertidor/config.py) | Comandos y variables de entorno |
| [`graph/`](./src/cvertidor/graph) | Estado, nodos, rutas, planificador, conversación y ejecución (`run_agent`, `resume_agent`, `chat_agent`) |
| [`pipeline.py`](./src/cvertidor/pipeline.py) | Extracción, generación y guardado, que usan los nodos |
| [`tools/`](./src/cvertidor/tools) | Herramientas del agente de conversación |
| [`memory/`](./src/cvertidor/memory) | Estado por hilo y memoria de largo plazo |
| [`rag/`](./src/cvertidor/rag) | Fragmentación, sincronización con pgvector y búsqueda |
| [`validation/`](./src/cvertidor/validation) | Chequeos deterministas y umbrales |
| [`llm/`](./src/cvertidor/llm) | Proveedores, respaldos, límites de uso, embeddings y modelo de decisión |
| [`ingestion/`](./src/cvertidor/ingestion) | Lectura de archivos y enmascarado de datos personales |
| [`prompts/`](./src/cvertidor/prompts), [`schemas/`](./src/cvertidor/schemas), [`render/`](./src/cvertidor/render) | Prompts, esquemas Pydantic y salida en Markdown y HTML |
| [`observability.py`](./src/cvertidor/observability.py), [`tracing.py`](./src/cvertidor/tracing.py) | Registro de auditoría y trazas en Langfuse |
| [`metrics.py`](./src/cvertidor/metrics.py), [`dashboard/app.py`](./dashboard/app.py) | Métricas sobre el registro y dashboard |
