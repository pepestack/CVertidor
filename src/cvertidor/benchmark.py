"""Benchmark de escenarios variables: repite el agente sobre varias ofertas y guarda lo necesario
para medir latencia, recursos, errores y consistencia (cvertidor metrics --bench <carpeta>).

Cada ejecución usa su propio hilo y el modo automático. Lo que el agente deja a una persona
(una escalación) se resuelve con una política fija y queda registrado como tal."""

import json
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cvertidor.config import Settings
from cvertidor.ingestion.pii import PLACEHOLDER_RE, mask_pii
from cvertidor.observability import AUDIT_FILE, classify_error

SAMPLES = Path("samples")
DEFAULT_CV = SAMPLES / "cv_sebastian_navarro.txt"
# Escenario -> oferta. Varían idioma (es/en) y afinidad con el CV (relacionada / no relacionada)
SCENARIOS = {
    "banco_es": SAMPLES / "oferta_data_engineer_banco.txt",
    "data_en": SAMPLES / "job_data_engineer_en.txt",
    "chef_es": SAMPLES / "oferta_no_relacionada_chef.txt",
}
# Fallos forzados: los modelos y la validación son los reales, solo se altera la generación
FORCED = {
    # El primer borrador trae una habilidad que el CV no tiene: los chequeos deben rechazarlo
    "falla_inventa": "banco_es",
    # Además, el reintento de generación falla como si el proveedor estuviera caído (503)
    "falla_modelo": "banco_es",
}
INVENTED_SKILL = "Kubernetes"
# Lo que se decide cuando el grafo pide una persona: no se aprueba en su nombre
PAUSE_POLICY = ("descartar", "omitir")
MAX_CONSECUTIVE_ERRORS = 3


class ForcedUnavailable(Exception):
    """Simula un 503 del proveedor de modelos"""
    status_code = 503


@dataclass
class Case:
    scenario: str
    job: Path
    repetition: int
    reprocess: bool
    forced: str | None = None


def plan_cases(repetitions: int, scenarios: list[str], forced: bool) -> list[Case]:
    """La primera repetición de cada oferta reprocesa el CV y la oferta (en frío); las demás
    reutilizan la memoria. Los fallos forzados van al final, una vez cada uno y sobre memoria.
    `scenarios` puede nombrar fallos forzados para repetir solo esos"""
    offers = [s for s in scenarios if s in SCENARIOS]
    cases = [Case(s, SCENARIOS[s], rep, reprocess=rep == 1) for s in offers for rep in range(1, repetitions + 1)]
    failures = [s for s in scenarios if s in FORCED] or (list(FORCED) if forced else [])
    cases += [Case(name, SCENARIOS[FORCED[name]], 1, reprocess=False, forced=name) for name in failures]
    return cases


@contextmanager
def forced_failure(kind: str | None) -> Iterator[None]:
    """Reemplaza la generación mientras dura una ejecución con fallo forzado"""
    if kind is None:
        yield
        return
    from cvertidor.graph import nodes

    original = nodes.generate_adapted_cv
    calls = 0

    def generate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1 and kind == "falla_modelo":
            raise ForcedUnavailable("UNAVAILABLE: fallo forzado por el benchmark")
        draft, raw = original(*args, **kwargs)
        if calls == 1:
            draft.technical_skills = [*(draft.technical_skills or []), INVENTED_SKILL]
        return draft, raw

    nodes.generate_adapted_cv = generate
    try:
        yield
    finally:
        nodes.generate_adapted_cv = original


def consistency_view(cv) -> dict[str, Any]:
    """Solo lo que comparan las métricas de consistencia: sin contacto, nombre ni resumen"""
    return {
        "technical_skills": list(cv.technical_skills or []),
        "work_history": [{"company": w.company, "role": w.role, "responsibilities": list(w.responsibilities)}
                         for w in cv.work_history],
        "projects": [{"name": p.name, "highlights": list(p.highlights)} for p in cv.projects or []],
    }


def _run_id_for(log: Path, thread_id: str) -> str | None:
    """El run_id de una ejecución que falló antes de devolver un resultado"""
    if not log.exists():
        return None
    for line in reversed(log.read_text(encoding="utf-8").splitlines()):
        event = json.loads(line) if line.strip() else {}
        if event.get("thread_id") == thread_id:
            return event.get("run_id")
    return None


def _append(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_case(case: Case, cv_text: str, thread_id: str, settings: Settings, embeddings_info,
             on_step: Callable[[str], None] = lambda message: None) -> tuple[dict, Any]:
    """Ejecuta un caso hasta el final: si el grafo pide una persona, decide la política fija"""
    from cvertidor.graph.runner import PendingDecision, resume_agent, run_agent
    from cvertidor.ingestion.loaders import load_text

    record: dict[str, Any] = {"pauses": []}
    with forced_failure(case.forced):
        outcome = run_agent(cv_text, load_text(str(case.job)), settings, embeddings_info,
                            thread_id=thread_id, reprocess=case.reprocess, auto_approve=True, on_step=on_step)
        while isinstance(outcome, PendingDecision):
            action = next(a for a in (*PAUSE_POLICY, *outcome.options) if a in outcome.options)
            record["pauses"].append({"kind": outcome.kind, "status": outcome.status, "decision": action})
            outcome = resume_agent(thread_id, action, None, settings, embeddings_info, on_step=on_step)
    record.update({
        "run_id": outcome.run_id,
        "outcome": "discarded" if outcome.discarded else "saved",
        "verdict": outcome.verdict.status,
        "verdict_source": outcome.verdict.source,
        "generation_attempts": outcome.generation_attempts,
        "cv_from_memory": outcome.cv_from_memory,
        "job_from_memory": outcome.job_from_memory,
    })
    return record, outcome


def run_benchmark(folder: Path, settings: Settings, cv_path: Path = DEFAULT_CV, repetitions: int = 5,
                  scenarios: list[str] | None = None, forced: bool = True, pause: float = 5.0,
                  report: Callable[[str], None] = print) -> list[dict]:
    """Corre la matriz y escribe en `folder`: audit.jsonl (el registro de auditoría de las
    ejecuciones), runs.jsonl (escenario y resultado de cada una) y outputs/<run_id>.json.
    Si la carpeta ya tiene resultados, los nuevos se agregan"""
    from cvertidor.ingestion.loaders import load_text
    from cvertidor.llm.embeddings import get_embeddings

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "outputs").mkdir(exist_ok=True)
    cases = plan_cases(repetitions, scenarios or list(SCENARIOS), forced)
    cv_text = load_text(str(cv_path))
    embeddings_info = get_embeddings(settings)
    stamp = folder.name
    records, names, consecutive_errors = [], set(), 0

    # Los CV renderizados no se necesitan para medir y llevan los datos de contacto: van a una carpeta temporal
    with tempfile.TemporaryDirectory() as rendered:
        run_settings = settings.model_copy(update={"log_dir": folder, "output_dir": Path(rendered)})
        for index, case in enumerate(cases, 1):
            if index > 1 and pause:
                time.sleep(pause)
            # El sufijo permite repetir un caso en la misma carpeta sin continuar el hilo anterior
            thread_id = f"bench-{stamp}-{case.scenario}-{case.repetition}-{uuid.uuid4().hex[:4]}"
            started = time.perf_counter()
            base = {"scenario": case.scenario, "repetition": case.repetition, "job": case.job.name,
                    "reprocess": case.reprocess, "forced": case.forced, "thread_id": thread_id,
                    "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            try:
                report(f"[{index}/{len(cases)}] {case.scenario} #{case.repetition}...")
                record, outcome = run_case(case, cv_text, thread_id, run_settings, embeddings_info,
                                           on_step=lambda m: report(f"    -> {m}"))
                names.add(outcome.parsed_cv.candidate_name)
                (folder / "outputs" / f"{outcome.run_id}.json").write_text(
                    json.dumps(consistency_view(outcome.adapted_cv), ensure_ascii=False, indent=2), encoding="utf-8")
                consecutive_errors = 0
            except Exception as error:
                # Un 503 o un 429 también es un dato: se registra y la matriz sigue
                record = {"run_id": _run_id_for(folder / AUDIT_FILE, thread_id), "outcome": "error",
                          "error": type(error).__name__, "error_category": classify_error(error)}
                consecutive_errors += 1
            record = {**base, **record, "wall_seconds": round(time.perf_counter() - started, 3)}
            _append(folder / "runs.jsonl", record)
            records.append(record)
            report(f"[{index}/{len(cases)}] {case.scenario} #{case.repetition}: {record['outcome']}"
                   f"{' (' + record['error_category'] + ')' if record.get('error_category') else ''}"
                   f", {record['wall_seconds']:.1f} s")
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                report(f"{MAX_CONSECUTIVE_ERRORS} errores seguidos: se detiene la matriz (¿cupo agotado?).")
                break
    leaks = find_personal_data(folder, names)
    report("Datos personales en los resultados: " + (", ".join(leaks) if leaks else "ninguno"))
    return records


def find_personal_data(folder: Path, names: set[str] = frozenset()) -> list[str]:
    """Revisa los archivos del benchmark antes de publicarlos: correos, teléfonos, RUT, URL y el
    nombre del candidato. Devuelve '<archivo>: <tipo>' por cada hallazgo"""
    found = []
    for path in sorted(p for p in Path(folder).rglob("*") if p.suffix in (".json", ".jsonl")):
        text = path.read_text(encoding="utf-8")
        kinds = {PLACEHOLDER_RE.match(key).group(1) for key in mask_pii(text).mapping}
        kinds |= {"NOMBRE" for name in names if name and name.lower() in text.lower()}
        found += [f"{path.relative_to(folder)}: {kind}" for kind in sorted(kinds)]
    return found


def new_folder(base: Path = Path("benchmarks")) -> Path:
    return base / datetime.now().strftime("%Y%m%d-%H%M%S")

