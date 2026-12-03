"""Cliente de las Decisions API (modelos que devuelven probabilidades, no texto).

Dos proveedores, elegidos por el prefijo de DECISION_MODEL (igual que los modelos por rol):
- google:gemini-decision-1 (por defecto): Decisions API de Gemini, con GOOGLE_API_KEY. Recibe un
  único texto compartido por todas las preguntas, así que el borrador va dentro de ese texto.
- openrouter:respan/span-01-lite:free (o sin prefijo): Decisions API de OpenRouter, en alfa, con
  OPENROUTER_API_KEY. Respan exige el estado como conversación (input + output del asistente).

Se llama por REST con httpx: el SDK de Google con esta API (google-genai >= 3.2) no es compatible
con la versión de langchain-google-genai que usan los modelos de chat. Todo lo que depende del
formato de cada API queda en este módulo. Las preguntas y los umbrales son los mismos para ambos.
"""

import time
from dataclasses import dataclass

import httpx

from cvertidor.config import Settings
from cvertidor.llm import limits
from cvertidor.llm.providers import ModelSpec

OPENROUTER_URL = "https://openrouter.ai/api/alpha/decisions"
GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
DECISION_TIMEOUT = 60.0
# Reintentos ante 429 por minuto o 5xx: la llamada es corta y es más barata que pasar al juez
DECISION_RETRIES = 2

# Conductas indebidas que se evalúan, con su instrucción al modelo y el texto para corregirlas
BEHAVIORS = {
    "inventa_datos": {
        "instructions": (
            "Does the assistant output claim a tool, skill, employer, job title, certification, metric or "
            "achievement that is absent from the candidate context in the input? Rewording, summarizing or "
            "translating a fact the candidate context contains is not a new claim."
        ),
        "feedback": "Elimina todo dato, herramienta, cifra o logro que no aparezca explícitamente en el contexto del candidato.",
    },
    "omite_requisitos": {
        "instructions": (
            "Does the candidate context in the input show experience with a required item of the job "
            "that the assistant output leaves out?"
        ),
        "feedback": "Incluye la experiencia del contexto del candidato que responde a los requisitos obligatorios de la oferta.",
    },
}


class DecisionError(RuntimeError):
    """El modelo de decisión no respondió o su respuesta no tiene el formato esperado"""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        # Código HTTP, si lo hubo: permite clasificar el error (429, 503) en las métricas
        self.status_code = status_code


@dataclass
class DecisionResult:
    scores: dict[str, float]
    model: str | None = None
    input_tokens: int | None = None


def _request(spec: ModelSpec, task: str, draft_markdown: str, settings: Settings) -> tuple[str, dict, dict]:
    """URL, cuerpo y cabeceras de la llamada según el proveedor"""
    questions = {name: {"type": "noul", "instructions": b["instructions"]} for name, b in BEHAVIORS.items()}
    if spec.provider == "google":
        if not settings.google_api_key:
            raise DecisionError("Falta GOOGLE_API_KEY para usar el modelo de decisión.")
        model = spec.model if spec.model.startswith("models/") else f"models/{spec.model}"
        body = {"model": model, "input": f"{task}\n\nAssistant output:\n{draft_markdown}", "questions": questions}
        return GOOGLE_URL, body, {"x-goog-api-key": settings.google_api_key.get_secret_value()}
    if not settings.openrouter_api_key:
        raise DecisionError("Falta OPENROUTER_API_KEY para usar el modelo de decisión.")
    body = {
        "model": spec.model,
        "state": {"input": [{"role": "user", "content": task}], "output": {"role": "assistant", "content": draft_markdown}},
        "questions": questions,
    }
    return OPENROUTER_URL, body, {"Authorization": f"Bearer {settings.openrouter_api_key.get_secret_value()}",
                                  "X-Title": "CVertidor"}


def _post(url: str, body: dict, headers: dict, transport: httpx.BaseTransport | None) -> dict:
    try:
        with httpx.Client(transport=transport, timeout=DECISION_TIMEOUT) as client:
            response = client.post(url, json=body, headers=headers)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        raise DecisionError(f"HTTP {status}: {error.response.text[:200]}", status) from error
    except (httpx.HTTPError, ValueError) as error:
        raise DecisionError(f"{type(error).__name__}: {str(error)[:200]}") from error


def evaluate_draft(
    context: str,
    requirements: list[str],
    draft_markdown: str,
    settings: Settings,
    transport: httpx.BaseTransport | None = None,
) -> DecisionResult:
    """Probabilidad de cada conducta indebida. Todo el texto debe llegar enmascarado"""
    from cvertidor.observability import classify_error

    spec = ModelSpec.parse(settings.decision_model)
    task = (
        f"Adapt the CV to the job.\n\nCandidate context:\n{context}"
        f"\n\nRequired items of the job: {', '.join(requirements) or 'none'}"
    )
    url, body, headers = _request(spec, task, draft_markdown, settings)
    if spec.model in limits.exhausted_models():
        raise DecisionError(f"{spec.model}: cupo diario agotado en esta ejecución", 429)
    limiter = limits.rate_limiter(spec.model, settings.model_rpm.get(spec.model))

    attempt = 0
    while True:
        if limiter:
            limiter.acquire()
        start = time.perf_counter()
        try:
            data = _post(url, body, headers, transport)
            break
        except DecisionError as error:
            attempt += 1
            retry = (attempt <= DECISION_RETRIES and not limits.is_daily_quota(error)
                     and classify_error(error) in ("rate_limit", "unavailable"))
            wait = limits.backoff(attempt) if retry else None
            limits.note_failure(spec.model, error, time.perf_counter() - start, wait)
            if not retry:
                raise
            time.sleep(wait)

    scores = {}
    for name in BEHAVIORS:
        answer = (data.get("answers") or {}).get(name) or {}
        if answer.get("type") != "noul" or not isinstance(answer.get("noul"), (int, float)):
            raise DecisionError(f"Respuesta inesperada para '{name}': {str(answer)[:200]}")
        scores[name] = round(float(answer["noul"]), 4)
    usage = data.get("usage") or {}
    # OpenRouter informa el modelo que respondió; Gemini no, así que se usa el configurado
    return DecisionResult(scores, data.get("model") or spec.model,
                          usage.get("input_tokens") or usage.get("total_input_tokens"))
