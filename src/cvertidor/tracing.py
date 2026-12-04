"""Trazas opcionales en Langfuse, sobre el registro de auditoría local (que sigue siendo la fuente principal).

Sin LANGFUSE_PUBLIC_KEY y LANGFUSE_SECRET_KEY no se importa Langfuse ni se abre ninguna conexión.
Con ellas, cada invocación del grafo (run, resume, chat) es una traza con sus nodos y llamadas a
modelos: la sesión es el hilo y el run_id enlaza la traza con audit.jsonl.

Privacidad: el estado del grafo lleva el CV original y el CV estructurado con los datos de contacto,
así que todo lo que sale pasa por `redact`:
- se omite el texto original del CV (`cv_text`);
- en todo texto se ocultan correos, teléfonos, RUT y URL (scrub_pii);
- el nombre y la ubicación del candidato se reemplazan en cuanto aparece su CV estructurado.
La llamada que estructura el CV no se envía (`untraced`): su entrada lleva el nombre antes de
conocerlo. Sus tiempos y tokens siguen en el registro local."""

import logging
import threading
from functools import lru_cache
from typing import Any

from pydantic import BaseModel

from cvertidor.config import Settings
from cvertidor.ingestion.pii import scrub_pii

log = logging.getLogger(__name__)

OMITTED = "[omitido]"
CANDIDATE = "[CANDIDATO]"
# Claves cuyo valor nunca se envía: el texto del CV tal como lo entregó la persona
REDACTED_KEYS = frozenset({"cv_text"})
# Datos del candidato que scrub_pii no detecta por forma y se reemplazan por valor
PERSONAL_FIELDS = ("candidate_name", "location")

# Configuración para invocar una cadena sin trazas (anula los callbacks heredados del grafo)
untraced = {"callbacks": []}

_lock = threading.Lock()
_personal: set[str] = set()


def enabled(settings: Settings) -> bool:
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key)


def _collect_personal(data: Any) -> None:
    """Registra el nombre y la ubicación de todo CV estructurado presente en `data`"""
    if isinstance(data, BaseModel):
        data = data.__dict__
    if isinstance(data, dict):
        if "candidate_name" in data:
            # Solo valores de texto: en el esquema de una herramienta (function_calling) la clave
            # candidate_name existe pero su valor es la definición del campo
            values = [data.get(f) for f in PERSONAL_FIELDS]
            with _lock:
                _personal.update(v.strip() for v in values if isinstance(v, str) and len(v.strip()) > 2)
        for value in data.values():
            _collect_personal(value)
    elif isinstance(data, (list, tuple)):
        for value in data:
            _collect_personal(value)


def _redact_text(text: str) -> str:
    text = scrub_pii(text)
    # Los más largos primero: una ubicación puede contener a otra
    for value in sorted(_personal, key=len, reverse=True):
        text = text.replace(value, CANDIDATE)
    return text


def _redact(data: Any) -> Any:
    if isinstance(data, str):
        return _redact_text(data)
    if data is None or isinstance(data, (bool, int, float)):
        return data
    if isinstance(data, BaseModel):
        data = data.model_dump(mode="json")
    if isinstance(data, dict):
        return {str(k): OMITTED if k in REDACTED_KEYS else _redact(v) for k, v in data.items()}
    if isinstance(data, (list, tuple, set)):
        return [_redact(v) for v in data]
    return _redact_text(str(data))


def redact(*, data: Any, **kwargs: Any) -> Any:
    """Función `mask` del cliente de Langfuse: se aplica a la entrada, salida y metadatos de cada
    observación antes de enviarla. Si falla, Langfuse envía un valor enmascarado completo"""
    _collect_personal(data)
    return _redact(data)


@lru_cache
def _client(public_key: str, secret_key: str, base_url: str):
    from langfuse import Langfuse

    # Se envía al salir del proceso (atexit) o con flush()
    return Langfuse(public_key=public_key, secret_key=secret_key, base_url=base_url, mask=redact)


def client(settings: Settings):
    if not enabled(settings):
        return None
    return _client(settings.langfuse_public_key, settings.langfuse_secret_key.get_secret_value(),
                   settings.langfuse_base_url)


def trace_config(settings: Settings, thread_id: str, run_id: str, kind: str) -> dict[str, Any]:
    """Callbacks y metadatos de Langfuse para una invocación del grafo; {} si está desactivado"""
    langfuse = client(settings)
    if langfuse is None:
        return {}
    from langfuse.langchain import CallbackHandler

    return {
        "callbacks": [CallbackHandler(public_key=settings.langfuse_public_key)],
        "run_name": f"cvertidor-{kind}",
        "metadata": {"langfuse_session_id": thread_id, "langfuse_tags": [kind], "run_id": run_id},
    }


def send_scores(settings: Settings, config: dict[str, Any], summary: dict[str, Any]) -> None:
    """Puntajes de la validación sobre la traza de la invocación, para filtrar y graficar en
    Langfuse. Solo números: ningún texto del CV. Un fallo aquí no afecta la ejecución"""
    langfuse = client(settings)
    handlers = config.get("callbacks") or []
    trace_id = getattr(handlers[0], "last_trace_id", None) if handlers else None
    if langfuse is None or trace_id is None or not summary.get("verdict"):
        return
    scores = {name: float(value) for name, value in (summary.get("scores") or {}).items()}
    scores["intentos_generacion"] = float(summary.get("generation_attempts") or 0)
    try:
        for name, value in scores.items():
            langfuse.create_score(trace_id=trace_id, name=name, value=value, data_type="NUMERIC")
        langfuse.create_score(trace_id=trace_id, name="aprobado", value=float(summary["verdict"] == "approved"),
                              data_type="BOOLEAN", comment=summary.get("verdict_source"))
    except Exception as error:
        log.warning("No se pudieron enviar los puntajes a Langfuse (%s).", type(error).__name__)


def status(settings: Settings) -> str:
    """Estado de Langfuse para `check-models`: comprueba las claves con una llamada al servidor"""
    langfuse = client(settings)
    if langfuse is None:
        return "desactivado (sin LANGFUSE_PUBLIC_KEY y LANGFUSE_SECRET_KEY)"
    try:
        ok = langfuse.auth_check()
    except Exception as error:
        return f"sin conexión con {settings.langfuse_base_url} ({type(error).__name__})"
    return f"activado en {settings.langfuse_base_url}" if ok else f"claves rechazadas por {settings.langfuse_base_url}"
