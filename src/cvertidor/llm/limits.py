"""Límites de uso de los proveedores de modelos.

- Ritmo: cada modelo con RPM configurado (MODEL_RPM) comparte un limitador en todo el proceso,
  así las llamadas esperan su turno en vez de recibir un 429 por minuto.
- Cupo diario: un modelo que responde 429 por cupo diario se omite el resto del proceso; la
  cadena pasa directo a su respaldo en vez de reintentarlo y esperar.
- Reintento: un modelo cede de inmediato a su respaldo, salvo que todos sus respaldos hayan
  agotado el cupo diario; entonces reintenta los fallos transitorios (503, 429 por minuto)
  con espera exponencial y aleatoria.
- Registro: cada fallo de un modelo (aunque el respaldo lo resuelva) se avisa por consola y se
  acumula para el evento de auditoría del nodo que lo llamó.

Los límites son del proceso: no conocen el uso de otras ejecuciones simultáneas ni el ya
consumido en el día."""

import logging
import random
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

log = logging.getLogger(__name__)

_lock = threading.Lock()
_limiters: dict[str, InMemoryRateLimiter] = {}
# Modelo -> hora (monotónica) en que se detectó su cupo diario agotado
_exhausted: dict[str, float] = {}
_failures: ContextVar[list[dict] | None] = ContextVar("model_failures", default=None)
TRANSIENT = ("unavailable", "rate_limit", "timeout", "network")
MAX_BACKOFF = 30.0

# Google: "GenerateRequestsPerDayPerProjectPerModel"; OpenRouter: "free-models-per-day"
DAILY_QUOTA_RE = re.compile(r"per.?day", re.I)


class QuotaExhaustedError(Exception):
    """El modelo ya agotó su cupo diario en este proceso: no se vuelve a llamar"""
    status_code = 429


def rate_limiter(model: str, rpm: float | None) -> InMemoryRateLimiter | None:
    """Limitador compartido del modelo: todas las cadenas que lo usan esperan el mismo turno"""
    if not rpm:
        return None
    with _lock:
        if model not in _limiters:
            # Balde de 1: espacia las llamadas de forma pareja, sin ráfagas al inicio del minuto
            _limiters[model] = InMemoryRateLimiter(requests_per_second=rpm / 60, check_every_n_seconds=0.1,
                                                   max_bucket_size=1)
        return _limiters[model]


def is_daily_quota(error: BaseException) -> bool:
    from cvertidor.llm.check import error_status

    if isinstance(error, QuotaExhaustedError):
        return True
    return error_status(error) == 429 and bool(DAILY_QUOTA_RE.search(str(error)))


def exhausted_models() -> list[str]:
    with _lock:
        return sorted(_exhausted)


def reset() -> None:
    """Olvida los cupos agotados (p. ej. al cambiar de día en un proceso largo)"""
    with _lock:
        _exhausted.clear()


def backoff(attempt: int) -> float:
    """Espera antes del reintento `attempt` (1, 2, ...): exponencial con un componente aleatorio,
    para que llamadas simultáneas no vuelvan a chocar en el mismo instante"""
    return min(MAX_BACKOFF, 2.0 ** attempt) + random.uniform(0, 1)


def _note_failure(model: str, error: BaseException, seconds: float, retry_in: float | None = None) -> str:
    from cvertidor.observability import classify_error

    daily = is_daily_quota(error)
    category = classify_error(error)
    if daily and not isinstance(error, QuotaExhaustedError):
        with _lock:
            _exhausted.setdefault(model, time.monotonic())
        log.warning("%s agotó su cupo diario: se usa el respaldo el resto de la ejecución.", model)
    elif retry_in is not None:
        log.warning("%s falló (%s, %.1f s) y sus respaldos no tienen cupo: reintento en %.1f s.",
                    model, category, seconds, retry_in)
    elif not daily:
        log.warning("%s falló (%s, %.1f s): se intenta el modelo de respaldo, si hay.", model, category, seconds)
    failures = _failures.get()
    if failures is not None:
        failures.append({"model": model, "category": category, "daily_quota": daily, "seconds": round(seconds, 3),
                         "retried": retry_in is not None})
    return category


def guarded(runnable: Runnable, model: str, fallbacks: list[str] = (), retries: int = 0) -> Runnable:
    """Envuelve un modelo de la cadena: lo omite si agotó su cupo diario, registra sus fallos y,
    si ninguno de sus `fallbacks` tiene cupo, reintenta hasta `retries` veces los fallos transitorios"""
    from cvertidor.observability import classify_error

    def call(value: Any, config: RunnableConfig) -> Any:
        if model in _exhausted:
            error = QuotaExhaustedError(f"{model}: cupo diario agotado en esta ejecución")
            _note_failure(model, error, 0.0)
            raise error
        attempt = 0
        while True:
            start = time.perf_counter()
            try:
                return runnable.invoke(value, config)
            except Exception as error:
                attempt += 1
                alone = all(f in _exhausted for f in fallbacks)
                retry = (alone and attempt <= retries and not is_daily_quota(error)
                         and classify_error(error) in TRANSIENT)
                wait = backoff(attempt) if retry else None
                _note_failure(model, error, time.perf_counter() - start, wait)
                if not retry:
                    raise
                time.sleep(wait)

    return RunnableLambda(call, name=f"limites[{model}]")


@contextmanager
def collect_failures() -> Iterator[list[dict]]:
    """Junta los fallos de modelos ocurridos dentro del bloque (un nodo del grafo)"""
    failures: list[dict] = []
    token = _failures.set(failures)
    try:
        yield failures
    finally:
        _failures.reset(token)
