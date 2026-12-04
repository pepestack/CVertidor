"""Etapas del flujo como funciones: extraer el CV, generar el CV adaptado y guardarlo.

Los nodos del grafo de LangGraph (cvertidor.graph) las orquestan y deciden el orden,
los reintentos y los caminos alternativos.
"""

import hashlib
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from pydantic import BaseModel

from cvertidor.config import Settings
from cvertidor.ingestion.pii import MaskResult, mask_pii, scrub_pii, unmask
from cvertidor.llm.providers import StructuredOutputError, get_structured_model
from cvertidor.prompts.generation import GENERATION_PROMPT, REVISION_BLOCK, VALIDATION_REVISION_BLOCK
from cvertidor.prompts.parsing import PARSING_PROMPT
from cvertidor.schemas.cv import Project, StandardCV, WorkExperience
from cvertidor.text import normalize
from cvertidor.tracing import untraced
from cvertidor.validation.checks import MAX_RESPONSIBILITIES, YEAR_RE

MIN_CV_LENGTH = 50              # Largo minimo de CV
MIN_JOB_DESC_LENGTH = 30        # Largo minimo de oferta de trabajo

# Datos de contacto: se restauran desde los marcadores y deben existir en el CV original
CONTACT_FIELDS = ("email", "phone", "linkedin_url", "portfolio_url")
CANDIDATE_TOKEN = "[CANDIDATO_1]"

# Pedir quitar algo, salvo que venga negado ("no quites", "sin eliminar"). "borr" y "sac" van con
# sus terminaciones para no confundirse con "borrador" o "sacrificio"
_REMOVAL_VERB_RE = re.compile(
    r"(?<!\bno )(?<!\bnot )(?<!\bsin )"
    r"\b(?:quit\w*|elimin\w*|borr(?:a|ar|e|en|es)\b|sac(?:a|ar|e|en|es)\b|omit\w*|remov\w*|delet\w*|drop\w*)"
)
# Cómo puede nombrar una persona cada sección que el sistema restaura (texto ya normalizado)
_SECTION_TERMS = {
    "work_history": re.compile(
        r"\b(?:experiencias?|laboral|cargos?|trabajos?|empleos?|responsabilidad\w*|logros?|tareas?|vinetas?"
        r"|bullets?|experience|jobs?|roles?|responsibilit\w*)\b"
    ),
    "education": re.compile(r"\b(?:educacion|estudios|formacion|titulos?|education|degrees?)\b"),
    "languages": re.compile(r"\b(?:idiomas?|languages?)\b"),
}


class InputError(ValueError):
    """Texto de entrada vacío o demasiado corto"""


class GenerationError(RuntimeError):
    """El modelo no devolvió una salida válida para el esquema pedido"""


@dataclass
class StepMetrics:
    step: str
    seconds: float
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


def validate_text(text: str | None, min_length: int, label: str) -> str:
    """Texto limpio; a diferencia del notebook no se reemplaza por datos de ejemplo"""
    cleaned = (text or "").strip()
    if len(cleaned) < min_length:
        raise InputError(f"{label} está vacío o tiene menos de {min_length} caracteres.")
    return cleaned


def _compact(value: str) -> str:
    """Forma comparable de un dato de contacto: sin esquema, espacios ni separadores"""
    value = re.sub(r"(?i)\b(https?://)?(www\.)?", "", value.strip())
    return re.sub(r"[\s()./:-]", "", value).lower()


def _map_strings(model: BaseModel, fn: Callable[[str], str]) -> BaseModel:
    """Aplica `fn` a todos los campos de texto del modelo"""
    def walk(value: Any) -> Any:
        if isinstance(value, str):
            return fn(value)
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        return value

    return type(model).model_validate(walk(model.model_dump()))


def unmask_model(model: BaseModel, mapping: dict[str, str]) -> BaseModel:
    """Restaura los marcadores de PII en todos los campos de texto del modelo"""
    return _map_strings(model, lambda value: unmask(value, mapping))


def mask_cv(cv: StandardCV, mapping: dict[str, str] | None = None) -> tuple[StandardCV, dict[str, str]]:
    """Copia del CV sin datos personales, con una sola numeración de marcadores. Es lo único
    que se indexa o se envía a los modelos después de la extracción. Es determinista: el
    mismo CV produce los mismos marcadores, así que no hay que guardar el mapeo.
    Con `mapping` (el del CV original) un borrador conserva los marcadores de ese CV"""
    mapping = dict(mapping or {})
    masked =_map_strings(cv, lambda value: mask_pii(value, mapping).text.replace(cv.candidate_name, CANDIDATE_TOKEN))
    mapping[CANDIDATE_TOKEN] = cv.candidate_name
    return masked, mapping


def restore_contact(parsed: StandardCV, masked: MaskResult, original_text: str) -> tuple[StandardCV, list[str]]:
    """Restaura los datos de contacto y descarta los que no aparecen en el CV original
    (los modelos gratuitos tienden a inventar correos, teléfonos o perfiles de LinkedIn)"""
    restored = unmask_model(parsed, masked.mapping)
    source = _compact(original_text)
    removed = []
    for name in CONTACT_FIELDS:
        value = getattr(restored, name)
        if value and _compact(value) not in source:
            removed.append(f"{name}={value!r}")
            setattr(restored, name, None)
    return restored, removed


def step_metrics(step: str, start: float, raw: Any = None) -> StepMetrics:
    usage = getattr(raw, "usage_metadata", None) or {}
    model = (getattr(raw, "response_metadata", None) or {}).get("model_name")
    return StepMetrics(step, time.perf_counter() - start, model, usage.get("input_tokens"), usage.get("output_tokens"))


def invoke_structured(chain, inputs: dict, what: str, config: dict | None = None):
    try:
        result = chain.invoke(inputs, config)
    except StructuredOutputError as error:
        # Ningún modelo de la cadena (principal ni fallbacks) devolvió una salida válida
        raise GenerationError(f"El modelo no devolvió un {what} válido: {error}") from error
    if result["parsed"] is None:
        raw = result["raw"]
        finish_reason = (raw.response_metadata or {}).get("finish_reason")
        raise GenerationError(
            f"El modelo no devolvió un {what} válido (finish_reason={finish_reason}): {result.get('parsing_error')}"
        )
    return result["parsed"], result["raw"]


def parse_cv(cv_text: str, settings: Settings) -> tuple[StandardCV, list[str], Any]:
    """Estructura el CV original. El modelo solo ve el texto con la PII enmascarada"""
    masked = mask_pii(cv_text)
    chain = PARSING_PROMPT | get_structured_model("parser", StandardCV, include_raw=True, settings=settings)
    # Sin trazas: la entrada aún lleva el nombre del candidato, que se conoce recién con la respuesta
    parsed, raw = invoke_structured(chain, {"cv_text": masked.text}, "StandardCV del CV original", untraced)
    restored, removed = restore_contact(parsed, masked, cv_text)
    return restored, removed, raw


def generate_adapted_cv(
    context: str,
    job_text: str,
    parsed_cv: StandardCV,
    settings: Settings,
    plan: str = "",
    current_draft: str | None = None,
    human_edit: bool = False,
) -> tuple[StandardCV, Any]:
    """Con `current_draft` edita ese borrador en vez de reescribir: según las correcciones de una
    persona (`human_edit`) o, si no, según lo que rechazó la validación"""
    chain = GENERATION_PROMPT | get_structured_model("generator", StandardCV, include_raw=True, settings=settings)
    block = REVISION_BLOCK if human_edit else VALIDATION_REVISION_BLOCK
    adapted, raw = invoke_structured(
        chain,
        {"context": context, "job_description": scrub_pii(job_text), "plan": plan or "- Sin instrucciones adicionales.",
         "revision": block.format(draft=current_draft) if current_draft else ""},
        "StandardCV adaptado",
    )
    # El contexto va enmascarado: se restauran los marcadores que el modelo haya copiado
    adapted = unmask_model(adapted, mask_cv(parsed_cv)[1])
    # Nombre y datos de contacto se copian del CV original, no del modelo
    adapted.candidate_name = parsed_cv.candidate_name
    adapted.location = parsed_cv.location
    for name in CONTACT_FIELDS:
        setattr(adapted, name, getattr(parsed_cv, name))
    # Una persona puede haber pedido cambiar un cargo
    if not human_edit:
        restore_roles(adapted, parsed_cv)
    return adapted, raw


def removal_requested(section: str, corrections: list[str]) -> bool:
    """Una persona pidió quitar esa sección o parte de ella. Una forma de pedirlo que no se detecte
    solo deja el dato en el CV, con un aviso; lo contrario perdería datos sin que nadie lo note"""
    terms = _SECTION_TERMS[section]
    return any(_REMOVAL_VERB_RE.search(text) and terms.search(text) for text in map(normalize, corrections))


def _source_role(work: WorkExperience, original: StandardCV) -> WorkExperience | None:
    """El cargo del CV original que corresponde a `work`: por empresa y, si la empresa tiene
    varios (proyectos de una misma institución, ascensos), por cargo o por fechas.
    None si no se puede saber cuál: elegir uno al azar mezcla datos de cargos distintos"""
    same_company = [w for w in original.work_history if _compact(w.company) == _compact(work.company)]
    if len(same_company) <= 1:
        return next(iter(same_company), None)
    for same in (lambda w: _compact(w.role) == _compact(work.role),
                 lambda w: _compact(w.duration or "") == _compact(work.duration or "")):
        if matches := [w for w in same_company if same(w)]:
            return matches[0]
    # Fechas traducidas ("August 2026" por "Agosto 2026"): sirven los años si identifican un solo cargo
    years = set(YEAR_RE.findall(work.duration or ""))
    by_years = [w for w in same_company if years and set(YEAR_RE.findall(w.duration or "")) == years]
    return by_years[0] if len(by_years) == 1 else None


def _source_project(project: Project, original: StandardCV) -> Project | None:
    """El proyecto del CV original que corresponde a `project`: por nombre, fechas o años,
    con el mismo criterio que _source_role. None si no se puede saber cuál"""
    candidates = original.projects or []
    for same in (lambda p: _compact(p.name) == _compact(project.name),
                 lambda p: bool(project.duration) and _compact(p.duration or "") == _compact(project.duration)):
        if matches := [p for p in candidates if same(p)]:
            return matches[0]
    years = set(YEAR_RE.findall(project.duration or ""))
    by_years = [p for p in candidates if years and set(YEAR_RE.findall(p.duration or "")) == years]
    return by_years[0] if len(by_years) == 1 else None


def _most_relevant_responsibilities(work: WorkExperience, retrieved_docs: Sequence[Document]) -> list[str]:
    """Primero las recuperadas para la oferta, en ese orden, y luego las demás del CV original.
    `sub_chunk_index` es la posición entre las responsabilidades no vacías (ver chunking)"""
    responsibilities = [r.strip() for r in work.responsibilities if r.strip()]
    retrieved = [
        d.metadata.get("sub_chunk_index") for d in retrieved_docs
        if d.metadata.get("section") == "work_history"
        and _compact(d.metadata.get("company") or "") == _compact(work.company)
        and _compact(d.metadata.get("role") or "") == _compact(work.role)
    ]
    valid = [i for i in retrieved if isinstance(i, int) and 0 <= i < len(responsibilities)]
    order = dict.fromkeys([*valid, *range(len(responsibilities))])
    return [responsibilities[i] for i in list(order)[:MAX_RESPONSIBILITIES]]


def restore_work_history(adapted: StandardCV, original: StandardCV, retrieved_docs: Sequence[Document] = ()) -> int:
    """Ante una oferta poco afín los modelos eliminan la experiencia o sus responsabilidades, y una
    instrucción no lo corrige. Todo está en el CV original: se copia lo más relevante para la oferta.
    Un cargo omitido cuando otros sí están no se restaura: elegir qué mostrar es parte de adaptar.
    Devuelve cuántos cargos se restauraron"""
    if not original.work_history:
        return 0
    section_missing = not adapted.work_history
    if section_missing:
        adapted.work_history = [w.model_copy(update={"responsibilities": []}) for w in original.work_history]

    filled = 0
    for work in adapted.work_history:
        if any(r.strip() for r in work.responsibilities):
            continue
        source = _source_role(work, original)
        if source and (bullets := _most_relevant_responsibilities(source, retrieved_docs)):
            work.responsibilities = bullets
            filled += 1
    return len(adapted.work_history) if section_missing else filled


def restore_missing_sections(adapted: StandardCV, original: StandardCV, sections: list[str]) -> list[str]:
    """Los chequeos revisan lo que hay en el borrador, no lo que falta: una sección que siempre
    debe ir y que el modelo dejó vacía se copia del CV original. Devuelve las restauradas"""
    source = original.model_copy(deep=True)
    restored = [name for name in sections if not getattr(adapted, name) and getattr(source, name)]
    for name in restored:
        setattr(adapted, name, getattr(source, name))
    return restored


def restore_roles(adapted: StandardCV, original: StandardCV) -> None:
    """Los cargos se conservan textualmente aunque el CV se traduzca (los modelos los
    traducen pese a la instrucción). Se emparejan con _source_role: con varios cargos en una
    empresa, un emparejamiento solo por empresa pondría el mismo cargo a todos"""
    for work in adapted.work_history:
        if source := _source_role(work, original):
            work.role = source.role
    # Igual con los nombres de los proyectos, que los modelos también traducen
    for project in adapted.projects or []:
        if source := _source_project(project, original):
            project.name = source.name


def ensure_db_available(db_url: str) -> None:
    """Falla rápido si la base no responde, antes de gastar llamadas a modelos (cupo diario)"""
    import psycopg

    with psycopg.connect(db_url, connect_timeout=5) as conn:
        conn.execute("SELECT 1")


def save_outputs(candidate_id: str, markdown: str, html: str, output_dir: Path, job_text: str = "") -> list[Path]:
    """Los nombres dependen del contenido: guardar lo mismo dos veces no duplica archivos, y un
    CV para otra oferta no sobrescribe el anterior. candidate_id solo contiene [a-z0-9_]"""
    output_dir.mkdir(parents=True, exist_ok=True)
    version = hashlib.sha256(f"{job_text}\n{markdown}".encode("utf-8")).hexdigest()[:8]
    paths = [output_dir / f"cv_{candidate_id}_{version}.md", output_dir / f"cv_{candidate_id}_{version}.html"]
    paths[0].write_text(markdown, encoding="utf-8")
    paths[1].write_text(html, encoding="utf-8")
    return paths
