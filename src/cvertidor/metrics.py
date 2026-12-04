"""Métricas de observabilidad calculadas sobre el registro de auditoría (audit.jsonl).

Funciones puras sobre listas de eventos: las usan la CLI (`cvertidor metrics`) y el dashboard.
Una ejecución se identifica por su run_id y puede tener varias invocaciones (run + resume),
cada una con su evento run_summary. Los registros anteriores a los resúmenes también se
pueden analizar: el resultado y la duración se reconstruyen desde los eventos de los nodos.

Un benchmark es una carpeta con:
    audit.jsonl              eventos de todas sus ejecuciones
    runs.jsonl               {"run_id", "scenario", ...} por ejecución
    outputs/<run_id>.json    CV adaptado de cada ejecución (para medir la consistencia)
"""

import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any

from cvertidor.observability import AUDIT_FILE, SUMMARY_NODE

# Nodos que esperan a una persona: su duración no es del agente
HUMAN_NODES = {"human_review", "human_escalation", "confirm_preference"}
VERDICT_NODES = ("validate", "judge")


# --- Carga ---------------------------------------------------------------------------------

def load_events(path: Path) -> list[dict]:
    """Eventos de un audit.jsonl, incluido el archivo rotado (.1) si existe, en orden temporal"""
    path = Path(path)
    events = []
    for file in (path.with_name(path.name + ".1"), path):
        if file.exists():
            with file.open(encoding="utf-8") as f:
                events += [json.loads(line) for line in f if line.strip()]
    return sorted(events, key=lambda e: (e["ts"], e.get("seq", 0)))


@dataclass
class Bench:
    events: list[dict]
    scenarios: dict[str, str]
    outputs: dict[str, dict]
    runs: list[dict] = field(default_factory=list)


def load_bench(folder: Path) -> Bench:
    folder = Path(folder)
    runs_file = folder / "runs.jsonl"
    runs = [json.loads(line) for line in runs_file.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if runs_file.exists() else []
    outputs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((folder / "outputs").glob("*.json"))}
    return Bench(load_events(folder / AUDIT_FILE), {r["run_id"]: r["scenario"] for r in runs if r.get("run_id")},
                 outputs, runs)


# --- Estadística básica --------------------------------------------------------------------

def percentile(values: list[float], p: float) -> float:
    """Percentil con interpolación lineal (igual que el método por defecto de numpy)"""
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def describe(values: list[float | None]) -> dict[str, float] | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 3),
        "std": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
        "max": round(max(values), 3),
    }


def rate(part: int, total: int) -> float | None:
    return round(part / total, 3) if total else None


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


# --- Ejecuciones ---------------------------------------------------------------------------

@dataclass
class RunRecord:
    run_id: str
    thread_id: str | None
    mode: str  # run | chat
    cache: str | None  # frio | memoria (solo en mode run)
    outcome: str  # saved | discarded | paused | chat_reply | error | unknown
    seconds: float
    input_tokens: int
    output_tokens: int
    model_calls: int
    cost_usd: float | None
    errors: int
    rss_peak_mb: float | None
    cpu_seconds: float | None
    generation_attempts: int
    retrieval_attempts: int
    escalated: bool
    first_verdict: str | None  # veredicto automático del primer borrador
    final_verdict: str | None
    scores: dict[str, float]
    skill_coverage: float | None
    error_categories: list[str]


def _start(event: dict) -> datetime:
    return datetime.fromisoformat(event["ts"]) - timedelta(seconds=event.get("seconds") or 0)


def _fallback_outcome(nodes: list[dict]) -> str:
    """Para registros sin run_summary"""
    if any(e.get("status") == "error" for e in nodes):
        return "error"
    last = nodes[-1]
    if last.get("status") == "paused":
        return "paused"
    if any(e["node"] == "render_and_save" for e in nodes):
        return "saved"
    if any(e.get("decision") == "descartar" for e in nodes if e["node"] in HUMAN_NODES):
        return "discarded"
    return "chat_reply" if any(e["node"] == "refine_agent" for e in nodes) else "unknown"


def build_runs(events: list[dict]) -> list[RunRecord]:
    by_run: dict[str, list[dict]] = defaultdict(list)
    for event in events:
        by_run[event["run_id"]].append(event)

    records = []
    for run_id, run_events in by_run.items():
        nodes = [e for e in run_events if e["node"] != SUMMARY_NODE]
        summaries = [e for e in run_events if e["node"] == SUMMARY_NODE]
        if not nodes:
            continue
        memory = next((e for e in nodes if e["node"] == "load_memory"), None)
        chat = any(e["node"] == "refine_agent" for e in nodes) or any(s.get("invocation") == "chat" for s in summaries)
        verdicts = [e for e in nodes if e["node"] in VERDICT_NODES]
        # Validación (y juez, si dudó) del primer borrador. Una escalación corregida reinicia los
        # intentos: solo cuenta el primer bloque con attempt 1
        first = []
        for e in verdicts:
            if e.get("attempt") != 1:
                if first:
                    break
                continue
            first.append(e)
        final_summary = next((s for s in reversed(summaries) if s.get("verdict")), None)
        generations = [e.get("attempt") or 0 for e in nodes if e["node"] == "generate"]
        retrievals = [e.get("attempt") or 0 for e in nodes if e["node"] == "retrieve"]
        plan = next((e for e in reversed(nodes) if e["node"] == "plan"), None)
        costs = [s.get("cost_usd") for s in summaries]

        if summaries:
            seconds = sum(s.get("seconds") or 0 for s in summaries)
            outcome = summaries[-1].get("outcome") or "unknown"
        else:
            # Sin resumen: desde el inicio del primer nodo hasta el fin del último (incluye pausas)
            end = max(datetime.fromisoformat(e["ts"]) for e in nodes)
            seconds = (end - min(_start(e) for e in nodes)).total_seconds()
            outcome = _fallback_outcome(nodes)

        records.append(RunRecord(
            run_id=run_id,
            thread_id=nodes[0].get("thread_id"),
            mode="chat" if chat else "run",
            cache=None if chat or memory is None else (
                "memoria" if memory.get("cv_from_memory") and memory.get("job_from_memory") else "frio"),
            outcome=outcome,
            seconds=round(seconds, 3),
            input_tokens=sum(e.get("input_tokens") or 0 for e in nodes),
            output_tokens=sum(e.get("output_tokens") or 0 for e in nodes),
            model_calls=sum(e.get("input_tokens") is not None for e in nodes),
            cost_usd=round(sum(costs), 6) if costs and all(c is not None for c in costs) else None,
            errors=sum(e.get("status") == "error" for e in nodes),
            rss_peak_mb=max((e["rss_mb"] for e in nodes if "rss_mb" in e), default=None),
            cpu_seconds=round(sum(s.get("cpu_seconds") or 0 for s in summaries), 3) if summaries else None,
            generation_attempts=max(generations, default=0),
            retrieval_attempts=max(retrievals, default=0),
            escalated=any(e["node"] == "human_escalation" for e in nodes),
            first_verdict=first[-1].get("verdict") if first else None,
            final_verdict=final_summary["verdict"] if final_summary else (verdicts[-1].get("verdict") if verdicts else None),
            scores=(final_summary or (verdicts[-1] if verdicts else {})).get("scores") or {},
            skill_coverage=plan.get("skill_coverage") if plan else None,
            error_categories=[e["error_category"] for e in nodes if e.get("error_category")],
        ))
    return records


# --- Métricas ------------------------------------------------------------------------------

def latency(events: list[dict], runs: list[RunRecord]) -> dict:
    by_node: dict[str, list[float]] = defaultdict(list)
    for e in events:
        if e["node"] != SUMMARY_NODE and e["node"] not in HUMAN_NODES and e.get("status") in ("ok", "error"):
            by_node[e["node"]].append(e.get("seconds") or 0)
    generated = [r for r in runs if r.mode == "run"]
    return {
        "nodes": {node: describe(values) for node, values in sorted(by_node.items())},
        "runs": {
            "total": describe([r.seconds for r in generated]),
            "frio": describe([r.seconds for r in generated if r.cache == "frio"]),
            "memoria": describe([r.seconds for r in generated if r.cache == "memoria"]),
            "chat": describe([r.seconds for r in runs if r.mode == "chat"]),
        },
    }


def resources(events: list[dict], runs: list[RunRecord]) -> dict:
    by_node: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0})
    for e in events:
        if e["node"] != SUMMARY_NODE and e.get("input_tokens") is not None:
            node = by_node[e["node"]]
            node["calls"] += 1
            node["input_tokens"] += e["input_tokens"]
            node["output_tokens"] += e.get("output_tokens") or 0
    costs = [r.cost_usd for r in runs]
    return {
        "tokens_per_run": describe([r.input_tokens + r.output_tokens for r in runs if r.mode == "run"]),
        "model_calls_per_run": describe([r.model_calls for r in runs if r.mode == "run"]),
        "tokens_by_node": dict(sorted(by_node.items())),
        "rss_peak_mb": max((r.rss_peak_mb for r in runs if r.rss_peak_mb is not None), default=None),
        "cpu_seconds_per_run": describe([r.cpu_seconds for r in runs if r.mode == "run"]),
        "cost_usd_total": round(sum(costs), 6) if costs and all(c is not None for c in costs) else None,
    }


def errors(events: list[dict], runs: list[RunRecord]) -> dict:
    nodes = [e for e in events if e["node"] != SUMMARY_NODE and e.get("status") in ("ok", "error")]
    failed = [e for e in nodes if e.get("status") == "error"]
    # Fallos que el nodo absorbió (juez caído, modelo de decisión no disponible, reintento fallido)
    recovered = [e for e in nodes if e.get("status") == "ok" and e.get("error_category")]
    by_node = Counter(e["node"] for e in failed + recovered)
    # Cada fallo de un modelo de la cadena, lo haya resuelto o no el respaldo
    model_failures = [f for e in nodes for f in e.get("model_failures") or []]
    return {
        "node_events": len(nodes),
        "node_errors": len(failed),
        "node_error_rate": rate(len(failed), len(nodes)),
        "recovered": len(recovered),
        "by_category": dict(Counter(e.get("error_category") or "sin_categoria" for e in failed + recovered)),
        "by_node": dict(by_node),
        "runs_with_error": sum(r.outcome == "error" for r in runs),
        "run_error_rate": rate(sum(r.outcome == "error" for r in runs), len(runs)),
        "model_failures": len(model_failures),
        "model_failures_by_model": dict(Counter(f"{f['model']} ({f['category']})" for f in model_failures)),
        "daily_quota_hits": sum(bool(f.get("daily_quota")) for f in model_failures),
    }


def quality(events: list[dict], runs: list[RunRecord]) -> dict:
    generated = [r for r in runs if r.mode == "run"]
    judged = [r for r in generated if r.first_verdict]
    validations = [e for e in events if e["node"] == "validate" and e.get("status") == "ok"]
    score_names = sorted({name for r in generated for name in r.scores})
    return {
        "outcomes": dict(Counter(r.outcome for r in generated)),
        # Aprobado automáticamente con el primer borrador, sin reintentos de corrección
        "first_pass_approval_rate": rate(sum(r.first_verdict == "approved" for r in judged), len(judged)),
        "final_approval_rate": rate(sum(r.final_verdict == "approved" for r in judged), len(judged)),
        "generation_attempts": describe([r.generation_attempts for r in generated if r.generation_attempts]),
        "retrieval_retry_rate": rate(sum(r.retrieval_attempts > 1 for r in generated), len(generated)),
        "escalation_rate": rate(sum(r.escalated for r in generated), len(generated)),
        # Validaciones rechazadas por los chequeos deterministas (antes del modelo de decisión)
        "check_rejection_rate": rate(sum(e.get("source") == "checks" for e in validations), len(validations)),
        "scores": {name: describe([r.scores.get(name) for r in generated]) for name in score_names},
        "skill_coverage": describe([r.skill_coverage for r in generated]),
    }


def _cv_sets(cv: dict) -> dict[str, set[str]]:
    work = cv.get("work_history") or []
    # Los proyectos cuentan como cargos y sus logros como responsabilidades; las salidas guardadas
    # antes de la sección de proyectos no traen la clave
    projects = cv.get("projects") or []
    return {
        "skills": {s.strip().lower() for s in cv.get("technical_skills") or []},
        "roles": {f"{w.get('company', '')}|{w.get('role', '')}".lower() for w in work}
                 | {f"proyecto|{p.get('name', '')}".lower() for p in projects},
        "responsibilities": {r.strip().lower() for w in work for r in w.get("responsibilities") or []}
                            | {h.strip().lower() for p in projects for h in p.get("highlights") or []},
    }


def consistency(runs: list[RunRecord], scenarios: dict[str, str], outputs: dict[str, dict]) -> dict:
    """Por escenario (mismo CV y oferta repetidos): cuánto se parecen las salidas entre sí"""
    by_scenario: dict[str, list[RunRecord]] = defaultdict(list)
    for r in runs:
        if r.run_id in scenarios:
            by_scenario[scenarios[r.run_id]].append(r)

    result = {}
    for scenario, group in sorted(by_scenario.items()):
        sets = [_cv_sets(outputs[r.run_id]) for r in group if r.run_id in outputs]
        pairs = list(combinations(sets, 2))
        verdicts = Counter(r.final_verdict for r in group)
        score_names = sorted({name for r in group for name in r.scores})
        result[scenario] = {
            "runs": len(group),
            "outputs": len(sets),
            # Similitud de Jaccard promedio entre cada par de salidas (1 = idénticas)
            "jaccard": {key: round(statistics.fmean(jaccard(a[key], b[key]) for a, b in pairs), 3) if pairs else None
                        for key in ("skills", "roles", "responsibilities")},
            "verdict_stability": rate(verdicts.most_common(1)[0][1], len(group)) if group else None,
            "outcomes": dict(Counter(r.outcome for r in group)),
            "seconds": describe([r.seconds for r in group]),
            "output_tokens": describe([r.output_tokens for r in group]),
            "scores": {name: describe([r.scores.get(name) for r in group]) for name in score_names},
        }
    return result


def summarize(events: list[dict], scenarios: dict[str, str] | None = None,
              outputs: dict[str, dict] | None = None) -> dict[str, Any]:
    runs = build_runs(events)
    report = {
        "runs": {"total": len(runs), "by_mode": dict(Counter(r.mode for r in runs)),
                 "by_cache": dict(Counter(r.cache for r in runs if r.cache))},
        "latency": latency(events, runs),
        "resources": resources(events, runs),
        "errors": errors(events, runs),
        "quality": quality(events, runs),
    }
    if scenarios:
        report["consistency"] = consistency(runs, scenarios, outputs or {})
    return report


# --- Texto para la CLI ---------------------------------------------------------------------

def _num(value: float | None, pattern: str = "{:.2f}") -> str:
    return "-" if value is None else pattern.format(value)


def _pct(value: float | None) -> str:
    return _num(value, "{:.0%}")


def _stats_row(label: str, stats: dict | None, pattern: str = "{:.2f}") -> str:
    if not stats:
        return f"  {label:<26} sin datos"
    return (f"  {label:<26} n={stats['n']:<4} p50 {_num(stats['p50'], pattern):>8}  p95 {_num(stats['p95'], pattern):>8}  "
            f"máx {_num(stats['max'], pattern):>8}  media {_num(stats['mean'], pattern):>8}  std {_num(stats['std'], pattern)}")


def format_report(report: dict) -> str:
    runs, lat, res, err, qual = (report[k] for k in ("runs", "latency", "resources", "errors", "quality"))
    lines = [
        f"Ejecuciones: {runs['total']} ({', '.join(f'{k} {v}' for k, v in runs['by_mode'].items()) or 'ninguna'}"
        f"{'; ' + ', '.join(f'{k} {v}' for k, v in runs['by_cache'].items()) if runs['by_cache'] else ''})",
        "",
        "Latencia de extremo a extremo (s)",
        *(_stats_row(name, stats) for name, stats in lat["runs"].items() if stats),
        "Latencia por nodo (s)",
        *(_stats_row(name, stats) for name, stats in lat["nodes"].items()),
        "",
        "Recursos",
        _stats_row("tokens/ejecución", res["tokens_per_run"], "{:.0f}"),
        _stats_row("llamadas/ejecución", res["model_calls_per_run"], "{:.0f}"),
        _stats_row("CPU s/ejecución", res["cpu_seconds_per_run"]),
        f"  memoria máxima             {_num(res['rss_peak_mb'], '{:.0f} MB')}",
        f"  costo total                {_num(res['cost_usd_total'], 'USD {:.4f}')}"
        f"{'' if res['cost_usd_total'] is not None else ' (configure MODEL_PRICES para estimarlo)'}",
        "  tokens por nodo:",
        *(f"    {node:<24} {t['calls']:>3} llamadas  {t['input_tokens']:>7} entrada  {t['output_tokens']:>6} salida"
          for node, t in res["tokens_by_node"].items()),
        "",
        "Errores",
        f"  nodos con error    {err['node_errors']} de {err['node_events']} ({_pct(err['node_error_rate'])}); "
        f"recuperados dentro del nodo: {err['recovered']}",
        f"  ejecuciones fallidas {err['runs_with_error']} ({_pct(err['run_error_rate'])})",
    ]
    if err["by_category"]:
        lines.append("  por categoría: " + ", ".join(f"{k} {v}" for k, v in err["by_category"].items()))
        lines.append("  por nodo: " + ", ".join(f"{k} {v}" for k, v in err["by_node"].items()))
    if err["model_failures"]:
        lines.append(f"  fallos de modelos (incluye los resueltos por el respaldo): {err['model_failures']}, "
                     f"cupo diario {err['daily_quota_hits']}")
        lines.append("    " + ", ".join(f"{k} {v}" for k, v in err["model_failures_by_model"].items()))
    lines += [
        "",
        "Calidad",
        "  resultados: " + (", ".join(f"{k} {v}" for k, v in qual["outcomes"].items()) or "ninguno"),
        f"  aprobado al primer intento {_pct(qual['first_pass_approval_rate'])}, "
        f"aprobado al final {_pct(qual['final_approval_rate'])}",
        f"  rechazo por chequeos deterministas {_pct(qual['check_rejection_rate'])} de las validaciones",
        f"  reintentos de recuperación {_pct(qual['retrieval_retry_rate'])}, escalación a una persona {_pct(qual['escalation_rate'])}",
        _stats_row("intentos generación", qual["generation_attempts"]),
        _stats_row("cobertura requisitos", qual["skill_coverage"]),
        *(_stats_row(name, stats, "{:.3f}") for name, stats in qual["scores"].items()),
    ]
    for scenario, c in (report.get("consistency") or {}).items():
        j = c["jaccard"]
        lines += [
            "",
            f"Consistencia: {scenario} ({c['runs']} ejecuciones, {c['outputs']} salidas)",
            f"  Jaccard habilidades {_num(j['skills'])}, cargos {_num(j['roles'])}, "
            f"responsabilidades {_num(j['responsibilities'])}",
            f"  estabilidad del veredicto {_pct(c['verdict_stability'])}; resultados: "
            + ", ".join(f"{k} {v}" for k, v in c["outcomes"].items()),
            _stats_row("latencia (s)", c["seconds"]),
            _stats_row("tokens de salida", c["output_tokens"], "{:.0f}"),
            *(_stats_row(name, stats, "{:.3f}") for name, stats in c["scores"].items()),
        ]
    return "\n".join(lines)
