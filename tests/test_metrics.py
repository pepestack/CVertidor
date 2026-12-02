import json

from cvertidor import cli
from cvertidor.metrics import build_runs, percentile, summarize


def event(run_id, node, ts, **details):
    return {"ts": f"2026-12-01T10:00:{ts:06.3f}+00:00", "run_id": run_id, "thread_id": f"h-{run_id}", "node": node,
            **details}


EVENTS = [
    # Ejecución con resumen: el CV vuelve de la memoria, la primera validación rechaza, se pausa y se retoma
    event("a", "load_memory", 0, status="ok", seconds=0.1, cv_from_memory=True, job_from_memory=True),
    event("a", "generate", 4, status="ok", seconds=4.0, attempt=1, model="m", input_tokens=100, output_tokens=50),
    event("a", "validate", 5, status="ok", seconds=1.0, attempt=1, verdict="rejected", source="checks"),
    event("a", "generate", 9, status="ok", seconds=4.0, attempt=2, model="m", input_tokens=120, output_tokens=60),
    event("a", "validate", 10, status="ok", seconds=1.0, attempt=2, verdict="approved", source="decision_model",
          scores={"inventa_datos": 0.1}, input_tokens=30),
    event("a", "human_review", 10.5, status="paused", seconds=0.0),
    event("a", "run_summary", 10.6, invocation="run", outcome="paused", seconds=10.0, verdict="approved",
          scores={"inventa_datos": 0.1}, cost_usd=0.001, cpu_seconds=0.5),
    event("a", "human_review", 40, status="ok", seconds=0.0, decision="aprobar"),
    event("a", "render_and_save", 41, status="ok", seconds=1.0),
    event("a", "run_summary", 41.1, invocation="resume", outcome="saved", seconds=1.5, verdict="approved",
          scores={"inventa_datos": 0.1}, cost_usd=0.0005, cpu_seconds=0.1),
    # Registro antiguo sin resumen: el juez falla y el nodo lo absorbe
    event("b", "load_memory", 0, status="ok", seconds=0.2, cv_from_memory=False, job_from_memory=True),
    event("b", "generate", 6, status="ok", seconds=5.0, attempt=1, input_tokens=200, output_tokens=80),
    event("b", "validate", 7, status="ok", seconds=1.0, attempt=1, verdict="uncertain", source="none"),
    event("b", "judge", 8, status="ok", seconds=1.0, attempt=1, verdict="uncertain", error="ServerError",
          error_category="unavailable"),
    event("b", "render_and_save", 9, status="ok", seconds=1.0),
]


def test_metricas_combinan_invocaciones_y_reconstruyen_registros_sin_resumen():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10, 20], 95) == 19.5

    runs = {r.run_id: r for r in build_runs(EVENTS)}
    a, b = runs["a"], runs["b"]
    # La espera de la persona (entre 10.6 y 40) no cuenta: solo la duración de cada invocación
    assert (a.outcome, a.seconds, a.cost_usd, a.cpu_seconds) == ("saved", 11.5, 0.0015, 0.6)
    assert (a.cache, a.first_verdict, a.final_verdict, a.generation_attempts) == ("memoria", "rejected", "approved", 2)
    assert (a.input_tokens, a.output_tokens, a.model_calls) == (250, 110, 3)
    # Sin resumen: del inicio del primer nodo (0 - 0.2) al fin del último (9)
    assert (b.outcome, b.seconds, b.cache, b.first_verdict) == ("saved", 9.2, "frio", "uncertain")

    report = summarize(EVENTS)
    assert report["errors"]["node_errors"] == 0
    assert report["errors"]["recovered"] == 1
    assert report["errors"]["by_category"] == {"unavailable": 1}
    assert report["quality"]["first_pass_approval_rate"] == 0.0
    assert report["quality"]["check_rejection_rate"] == 0.333
    assert report["resources"]["cost_usd_total"] is None  # b no tiene costo: el total no se estima
    assert "human_review" not in report["latency"]["nodes"]


def test_cli_metrics_de_un_benchmark_mide_la_consistencia(tmp_path, capsys):
    events = [event(run_id, "generate", i, status="ok", seconds=1.0, attempt=1, input_tokens=10, output_tokens=5)
              for i, run_id in enumerate(("r1", "r2"))]
    (tmp_path / "audit.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    (tmp_path / "runs.jsonl").write_text("\n".join(json.dumps({"run_id": r, "scenario": "banco"}) for r in ("r1", "r2")),
                                         encoding="utf-8")
    (tmp_path / "outputs").mkdir()
    for run_id, skills in (("r1", ["Python", "SQL"]), ("r2", ["python", "DBT"])):
        cv = {"technical_skills": skills, "work_history": [{"company": "X", "role": "DE", "responsibilities": ["a"]}]}
        (tmp_path / "outputs" / f"{run_id}.json").write_text(json.dumps(cv), encoding="utf-8")

    assert cli.main(["metrics", "--bench", str(tmp_path), "--json"]) == 0
    consistency = json.loads(capsys.readouterr().out)["consistency"]["banco"]
    # {python, sql} frente a {python, dbt}: 1 en común de 3
    assert consistency["jaccard"] == {"skills": 0.333, "roles": 1.0, "responsibilities": 1.0}
    assert consistency["outputs"] == 2
