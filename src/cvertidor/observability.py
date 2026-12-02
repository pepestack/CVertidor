"""Registro de auditoría local en JSONL: un evento por nodo del grafo y un resumen por ejecución.

Funciona sin red ni Langfuse. No guarda textos del CV ni de la oferta, solo decisiones,
métricas y conteos; el candidato se identifica con un hash de su ID (que deriva del nombre).
"""

import hashlib
import json
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

import httpx
import psutil
from pydantic import ValidationError

from cvertidor.llm.check import error_status
from cvertidor.llm.decisions import DecisionError
from cvertidor.pipeline import GenerationError

AUDIT_FILE = "audit.jsonl"
MAX_BYTES = 5 * 1024 * 1024  # Al superar este tamaño se rota a audit.jsonl.1
SUMMARY_NODE = "run_summary"

_PROCESS = psutil.Process()


def anonymize(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def classify_error(error: BaseException) -> str:
    """Categoría estable del error, para contar fallos por tipo en las métricas"""
    status = error_status(error)
    if status == 429:
        return "rate_limit"
    if status in (500, 502, 503, 504):
        return "unavailable"
    if status in (401, 402, 403):
        return "auth"
    chain = [e for e in (error, error.__cause__, error.__context__) if e is not None]
    if any(isinstance(e, (TimeoutError, httpx.TimeoutException)) for e in chain):
        return "timeout"
    if any(isinstance(e, (ConnectionError, socket.gaierror, httpx.TransportError)) for e in chain):
        return "network"
    if any(isinstance(e, (GenerationError, ValidationError, json.JSONDecodeError)) for e in chain):
        return "schema"
    if isinstance(error, DecisionError):
        return "decision_api"
    return "other"


def estimate_cost(model: str | None, input_tokens: int | None, output_tokens: int | None,
                  prices: dict[str, tuple[float, float]]) -> float | None:
    """Costo en USD según la tabla de precios (USD por millón de tokens de entrada y salida).
    None si el modelo no tiene precio configurado: no se inventa un valor"""
    if not model or model not in prices:
        return None
    price_in, price_out = prices[model]
    return round(((input_tokens or 0) * price_in + (output_tokens or 0) * price_out) / 1_000_000, 6)


class ResourceSample:
    """Memoria (RSS) y tiempo de CPU del proceso entre el inicio y el fin de un nodo.

    El CPU es del proceso completo: ingest_cv y analyze_job corren en paralelo y cada uno
    incluye el tiempo del otro mientras se solapan. El RSS es una foto al terminar el nodo"""

    def __init__(self):
        self._rss = _PROCESS.memory_info().rss
        self._cpu = sum(_PROCESS.cpu_times()[:2])

    def finish(self) -> dict[str, float]:
        rss = _PROCESS.memory_info().rss
        return {
            "rss_mb": round(rss / 2**20, 1),
            "rss_delta_mb": round((rss - self._rss) / 2**20, 1),
            "cpu_seconds": round(sum(_PROCESS.cpu_times()[:2]) - self._cpu, 3),
        }


class AuditLog:
    def __init__(self, log_dir: Path | None, run_id: str, thread_id: str | None = None):
        # log_dir=None desactiva la escritura (ej. en tests que no la necesitan)
        self.path = Path(log_dir) / AUDIT_FILE if log_dir else None
        self.run_id = run_id
        self.thread_id = thread_id
        self.events: list[dict[str, Any]] = []
        # Los nodos paralelos del grafo pueden registrar al mismo tiempo
        self._lock = threading.Lock()

    def record(self, node: str, **details: Any) -> dict[str, Any]:
        with self._lock:
            event = {
                "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                "event_id": uuid.uuid4().hex[:12],
                "run_id": self.run_id,
                "thread_id": self.thread_id,
                # Orden dentro de esta invocación: los nodos paralelos pueden empatar en ts
                "seq": len(self.events) + 1,
                "node": node,
                **details,
            }
            self.events.append(event)
            if self.path:
                self._write(event)
        return event

    @contextmanager
    def invocation(self, kind: str, prices: dict[str, tuple[float, float]] | None = None) -> Iterator[dict]:
        """Registra un resumen al terminar una invocación del grafo (run, resume o chat), también
        si falla. El llamador completa el dict con lo que solo él conoce (resultado, veredicto)"""
        start, resources = time.perf_counter(), ResourceSample()
        extra: dict[str, Any] = {}
        try:
            yield extra
        except Exception as error:
            extra.update(outcome="error", error=type(error).__name__, error_category=classify_error(error))
            raise
        finally:
            # CPU medido una vez para toda la invocación: sumar el de los nodos contaría dos veces el solapamiento
            self.record(SUMMARY_NODE, invocation=kind, seconds=round(time.perf_counter() - start, 3),
                        cpu_seconds=resources.finish()["cpu_seconds"], **self._totals(prices or {}), **extra)

    def _totals(self, prices: dict[str, tuple[float, float]]) -> dict[str, Any]:
        nodes = [e for e in self.events if e["node"] != SUMMARY_NODE]
        costs = [estimate_cost(e.get("model"), e.get("input_tokens"), e.get("output_tokens"), prices)
                 for e in nodes if e.get("input_tokens") is not None]
        known = [c for c in costs if c is not None]
        return {
            "nodes": len(nodes),
            "model_calls": len(costs),
            "input_tokens": sum(e.get("input_tokens") or 0 for e in nodes),
            "output_tokens": sum(e.get("output_tokens") or 0 for e in nodes),
            # Solo si todas las llamadas tienen precio; si no, el total quedaría subestimado
            "cost_usd": round(sum(known), 6) if costs and len(known) == len(costs) else None,
            "errors": sum(e.get("status") == "error" or bool(e.get("error")) for e in nodes),
            "rss_peak_mb": max((e["rss_mb"] for e in nodes if "rss_mb" in e), default=None),
        }

    def _write(self, event: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > MAX_BYTES:
            self.path.replace(self.path.with_name(AUDIT_FILE + ".1"))
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
