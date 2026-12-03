"""Dashboard de monitoreo de CVertidor.

Lee el registro de auditoría (logs/audit.jsonl) o una carpeta de benchmark y reutiliza las mismas
métricas que `cvertidor metrics`. Ejecutar desde la raíz del repositorio:

    uv run --group dashboard streamlit run dashboard/app.py
"""

from datetime import datetime, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from cvertidor.metrics import AUDIT_FILE, HUMAN_NODES, SUMMARY_NODE, build_runs, load_bench, load_events, summarize

# Paleta: tres primeros tonos categóricos (distinguibles con daltonismo en cualquier par) y
# colores de estado reservados para los resultados, siempre acompañados de su nombre
SERIES = ["#257de0", "#f47230", "#00b894"]
OUTCOME_COLORS = {"saved": "#0aac23", "chat_reply": "#257de0", "paused": "#fbb315", "discarded": "#f18a59",
                  "error": "#dc3c3d", "unknown": "#9c9c9c"}
OUTCOME_LABELS = {"saved": "guardado", "chat_reply": "respuesta de chat", "paused": "en pausa",
                  "discarded": "descartado", "error": "error", "unknown": "desconocido"}
THRESHOLD = 0.5  # umbral de rechazo del modelo de decisión

st.set_page_config(page_title="CVertidor · Monitoreo", layout="wide")


# --- Datos ---------------------------------------------------------------------------------

def sources() -> dict[str, Path]:
    """Fuentes disponibles: el registro en vivo, los benchmarks de evidencia y los benchmarks locales"""
    found = {"Registro en vivo (logs/audit.jsonl)": Path("logs") / AUDIT_FILE}
    for evidence in sorted(Path("docs/evidencia/ep3").glob("benchmark*")):
        if (evidence / AUDIT_FILE).exists():
            found[f"Evidencia: {evidence.name} (docs/evidencia/ep3)"] = evidence
    for folder in sorted(Path("benchmarks").glob("*"), reverse=True):
        if (folder / AUDIT_FILE).exists():
            found[f"Benchmark {folder.name}"] = folder
    return found


@st.cache_data(ttl=30)
def load(path: str) -> tuple[list[dict], dict[str, str], dict[str, dict]]:
    source = Path(path)
    if source.is_dir():
        bench = load_bench(source)
        return bench.events, bench.scenarios, bench.outputs
    return (load_events(source) if source.exists() else []), {}, {}


def start_of(event: dict) -> datetime:
    return datetime.fromisoformat(event["ts"]) - timedelta(seconds=event.get("seconds") or 0)


def runs_frame(events: list[dict], scenarios: dict[str, str]) -> pd.DataFrame:
    starts: dict[str, datetime] = {}
    models: dict[str, set[str]] = {}
    for e in events:
        if e["node"] == SUMMARY_NODE:
            continue
        starts[e["run_id"]] = min(starts.get(e["run_id"], start_of(e)), start_of(e))
        if e.get("model"):
            models.setdefault(e["run_id"], set()).add(e["model"])
    rows = []
    for r in build_runs(events):
        rows.append({
            "run_id": r.run_id, "inicio": starts.get(r.run_id), "modo": r.mode, "cache": r.cache or "-",
            "escenario": scenarios.get(r.run_id, "-"), "resultado": r.outcome,
            "resultado_es": OUTCOME_LABELS.get(r.outcome, r.outcome), "segundos": r.seconds,
            "tokens_entrada": r.input_tokens, "tokens_salida": r.output_tokens,
            "tokens": r.input_tokens + r.output_tokens, "llamadas": r.model_calls, "costo_usd": r.cost_usd,
            "cpu_s": r.cpu_seconds, "rss_mb": r.rss_peak_mb, "intentos": r.generation_attempts,
            "escalado": r.escalated, "veredicto_inicial": r.first_verdict, "veredicto_final": r.final_verdict,
            "cobertura": r.skill_coverage, "modelos": ", ".join(sorted(models.get(r.run_id, []))),
            **{f"score_{k}": v for k, v in r.scores.items()},
        })
    return pd.DataFrame(rows)


def nodes_frame(events: list[dict]) -> pd.DataFrame:
    rows = [{
        "run_id": e["run_id"], "nodo": e["node"], "estado": e.get("status"), "segundos": e.get("seconds") or 0,
        "inicio": start_of(e), "fin": datetime.fromisoformat(e["ts"]), "modelo": e.get("model") or "-",
        "tokens_entrada": e.get("input_tokens"), "tokens_salida": e.get("output_tokens"),
        "categoria_error": e.get("error_category"), "intento": e.get("attempt"),
        "fallos_modelo": len(e.get("model_failures") or []),
    } for e in events if e["node"] != SUMMARY_NODE]
    return pd.DataFrame(rows)


def outcome_color() -> alt.Color:
    labels = [OUTCOME_LABELS[k] for k in OUTCOME_COLORS]
    return alt.Color("resultado_es:N", title="Resultado",
                     scale=alt.Scale(domain=labels, range=list(OUTCOME_COLORS.values())))


def chart(spec: alt.Chart, height: int = 280) -> None:
    st.altair_chart(spec.properties(height=height), width="stretch")


def table_view(df: pd.DataFrame, label: str = "Ver datos en tabla") -> None:
    with st.expander(label):
        st.dataframe(df, width="stretch", hide_index=True)


# --- Barra lateral: fuente y filtros ----------------------------------------------------------

available = sources()
st.sidebar.title("CVertidor")
choice = st.sidebar.selectbox("Fuente de datos", list(available))
events, scenarios, outputs = load(str(available[choice]))
if not events:
    st.info(f"No hay eventos en {available[choice]}. Ejecute el agente o elija un benchmark.")
    st.stop()

runs = runs_frame(events, scenarios)
first_day, last_day = runs["inicio"].min().date(), runs["inicio"].max().date()
dates = st.sidebar.date_input("Fechas", (first_day, last_day), min_value=first_day, max_value=last_day)
selected_scenarios = st.sidebar.multiselect("Escenario", sorted(runs["escenario"].unique()),
                                            disabled=not scenarios, placeholder="Todos")
all_models = sorted({m for value in runs["modelos"] for m in value.split(", ") if m})
selected_models = st.sidebar.multiselect("Modelo", all_models, placeholder="Todos")
selected_outcomes = st.sidebar.multiselect("Resultado", sorted(runs["resultado_es"].unique()), placeholder="Todos")

mask = pd.Series(True, index=runs.index)
if isinstance(dates, tuple) and len(dates) == 2:
    mask &= runs["inicio"].dt.date.between(*dates)
if selected_scenarios:
    mask &= runs["escenario"].isin(selected_scenarios)
if selected_models:
    mask &= runs["modelos"].apply(lambda value: any(m in value.split(", ") for m in selected_models))
if selected_outcomes:
    mask &= runs["resultado_es"].isin(selected_outcomes)
runs = runs[mask]
kept = set(runs["run_id"])
events = [e for e in events if e["run_id"] in kept]
if runs.empty:
    st.warning("Ningún resultado con estos filtros.")
    st.stop()

report = summarize(events, {k: v for k, v in scenarios.items() if k in kept} or None,
                   {k: v for k, v in outputs.items() if k in kept} or None)
nodes = nodes_frame(events)
st.sidebar.caption(f"{len(runs)} ejecuciones · {len(events)} eventos")

tabs = st.tabs(["Resumen", "Latencia", "Recursos", "Calidad y consistencia", "Errores", "Traza de una ejecución"])


def pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


# --- Resumen -----------------------------------------------------------------------------------

with tabs[0]:
    st.header("Resumen")
    quality, errs, lat, res = report["quality"], report["errors"], report["latency"]["runs"], report["resources"]
    cols = st.columns(6)
    cols[0].metric("Ejecuciones", len(runs), help="Generaciones y turnos de chat; una pausa y su retoma cuentan como una")
    cols[1].metric("Aprobado al final", pct(quality["final_approval_rate"]),
                   help="Generaciones cuyo veredicto final fue aprobado")
    cols[2].metric("Ejecuciones con error", pct(errs["run_error_rate"]))
    p95 = (lat["total"] or {}).get("p95")
    cols[3].metric("Latencia p95", "-" if p95 is None else f"{p95:.1f} s", help="De extremo a extremo, sin esperas humanas")
    tokens = (res["tokens_per_run"] or {}).get("p50")
    cols[4].metric("Tokens por ejecución (p50)", "-" if tokens is None else f"{tokens:,.0f}")
    cost = res["cost_usd_total"]
    cols[5].metric("Costo estimado", "-" if cost is None else f"US$ {cost:.4f}",
                   help="Requiere MODEL_PRICES para todos los modelos usados")

    st.subheader("Ejecuciones en el tiempo")
    chart(alt.Chart(runs).mark_circle(size=90, opacity=0.9, stroke="white", strokeWidth=2).encode(
        x=alt.X("inicio:T", title=None),
        y=alt.Y("segundos:Q", title="Duración (s)"),
        color=outcome_color(),
        tooltip=["run_id", "escenario", "cache", "resultado_es", alt.Tooltip("segundos:Q", format=".1f"), "tokens", "modelos"],
    ))
    table_view(runs)


# --- Latencia ----------------------------------------------------------------------------------

with tabs[1]:
    st.header("Latencia")
    timed = nodes[nodes["estado"].isin(["ok", "error"]) & ~nodes["nodo"].isin(HUMAN_NODES)]
    order = timed.groupby("nodo")["segundos"].median().sort_values(ascending=False).index.tolist()
    st.subheader("Duración por nodo")
    st.caption("Caja: percentiles 25–75 y mediana; bigotes hasta 1,5 veces el rango intercuartil; puntos: casos extremos.")
    chart(alt.Chart(timed).mark_boxplot(size=18, color=SERIES[0], median={"color": "white"}).encode(
        y=alt.Y("nodo:N", sort=order, title=None),
        x=alt.X("segundos:Q", title="Segundos"),
        tooltip=["nodo", alt.Tooltip("segundos:Q", format=".2f")],
    ), height=max(220, 32 * len(order)))
    table_view(pd.DataFrame(report["latency"]["nodes"]).T.reset_index(names="nodo"), "Ver percentiles por nodo")

    generated = runs[runs["modo"] == "run"]
    left, right = st.columns(2)
    with left:
        st.subheader("Extremo a extremo: en frío vs con memoria")
        chart(alt.Chart(generated).mark_tick(thickness=2, size=28).encode(
            y=alt.Y("cache:N", title=None, sort=["frio", "memoria"]),
            x=alt.X("segundos:Q", title="Segundos"),
            color=alt.Color("cache:N", title="Caché", scale=alt.Scale(domain=["frio", "memoria"], range=SERIES[:2])),
            tooltip=["run_id", "escenario", alt.Tooltip("segundos:Q", format=".1f")],
        ), height=200)
        stats = {k: v for k, v in report["latency"]["runs"].items() if v}
        table_view(pd.DataFrame(stats).T.reset_index(names="grupo"), "Ver percentiles")
    with right:
        if scenarios:
            st.subheader("Por escenario")
            chart(alt.Chart(generated[generated["escenario"] != "-"]).mark_boxplot(
                size=18, color=SERIES[0], median={"color": "white"}).encode(
                y=alt.Y("escenario:N", title=None),
                x=alt.X("segundos:Q", title="Segundos"),
            ), height=200)


# --- Recursos ----------------------------------------------------------------------------------

with tabs[2]:
    st.header("Recursos")
    by_node = pd.DataFrame([
        {"nodo": node, "tipo": kind, "tokens": values[key]}
        for node, values in report["resources"]["tokens_by_node"].items()
        for kind, key in (("entrada", "input_tokens"), ("salida", "output_tokens"))
    ])
    st.subheader("Tokens por nodo")
    if by_node.empty:
        st.info("Sin llamadas a modelos con tokens registrados.")
    else:
        chart(alt.Chart(by_node).mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2).encode(
            y=alt.Y("nodo:N", sort="-x", title=None),
            x=alt.X("sum(tokens):Q", title="Tokens"),
            color=alt.Color("tipo:N", title="Tokens de", scale=alt.Scale(domain=["entrada", "salida"], range=SERIES[:2])),
            tooltip=["nodo", "tipo", alt.Tooltip("sum(tokens):Q", format=",")],
        ))
        table_view(by_node)

    generated = runs[runs["modo"] == "run"]
    left, right = st.columns(2)
    for column, field, title in ((left, "cpu_s", "CPU por ejecución (s)"), (right, "rss_mb", "Memoria máxima del proceso (MB)")):
        with column:
            st.subheader(title)
            data = generated.dropna(subset=[field])
            if data.empty:
                st.info("Sin datos: registros anteriores a la telemetría de recursos.")
                continue
            chart(alt.Chart(data).mark_bar(cornerRadiusEnd=4, color=SERIES[0]).encode(
                x=alt.X("run_id:N", sort=alt.EncodingSortField("inicio"), title=None, axis=alt.Axis(labels=False, ticks=False)),
                y=alt.Y(f"{field}:Q", title=title),
                tooltip=["run_id", "escenario", alt.Tooltip(f"{field}:Q", format=".2f")],
            ), height=220)
    if generated["costo_usd"].notna().any():
        st.subheader("Costo estimado por ejecución (US$)")
        chart(alt.Chart(generated.dropna(subset=["costo_usd"])).mark_bar(cornerRadiusEnd=4, color=SERIES[0]).encode(
            x=alt.X("run_id:N", sort=alt.EncodingSortField("inicio"), title=None, axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y("costo_usd:Q", title="US$"),
            tooltip=["run_id", alt.Tooltip("costo_usd:Q", format=".5f")],
        ), height=220)
    else:
        st.caption("Costo: configure MODEL_PRICES para estimarlo. Los modelos gratuitos registran tokens sin costo.")


# --- Calidad y consistencia -----------------------------------------------------------------------

with tabs[3]:
    st.header("Calidad y consistencia")
    quality = report["quality"]
    cols = st.columns(4)
    cols[0].metric("Aprobado al primer intento", pct(quality["first_pass_approval_rate"]))
    cols[1].metric("Rechazo por chequeos", pct(quality["check_rejection_rate"]), help="De las validaciones")
    cols[2].metric("Escalado a una persona", pct(quality["escalation_rate"]))
    cols[3].metric("Reintento de recuperación", pct(quality["retrieval_retry_rate"]))

    score_cols = [c for c in runs.columns if c.startswith("score_")]
    if score_cols:
        st.subheader("Puntajes del modelo de decisión")
        st.caption(f"Probabilidad de cada conducta indebida. La línea marca el umbral de rechazo ({THRESHOLD}).")
        scores = runs.melt(id_vars=["run_id"], value_vars=score_cols, var_name="conducta", value_name="puntaje").dropna()
        scores["conducta"] = scores["conducta"].str.removeprefix("score_")
        rule = alt.Chart(pd.DataFrame({"umbral": [THRESHOLD]})).mark_rule(
            color="#dc3c3d", strokeDash=[4, 4], strokeWidth=2).encode(x="umbral:Q")
        for column, (behavior, group) in zip(st.columns(scores["conducta"].nunique()), scores.groupby("conducta")):
            with column:
                bars = alt.Chart(group).mark_bar(cornerRadiusEnd=4, color=SERIES[0], stroke="white", strokeWidth=2).encode(
                    x=alt.X("puntaje:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title=f"{behavior} (puntaje)",
                            scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("count():Q", title="Ejecuciones"),
                    tooltip=[alt.Tooltip("puntaje:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title="Puntaje"),
                             alt.Tooltip("count():Q", title="Ejecuciones")],
                )
                chart(bars + rule, height=200)

    left, right = st.columns(2)
    generated = runs[runs["modo"] == "run"]
    with left:
        st.subheader("Intentos de generación")
        st.caption("Ejecuciones que llegaron a generar un borrador.")
        chart(alt.Chart(generated[generated["intentos"] > 0]).mark_bar(cornerRadiusEnd=4, color=SERIES[0]).encode(
            x=alt.X("intentos:O", title="Intentos", axis=alt.Axis(labelAngle=0)), y=alt.Y("count():Q", title="Ejecuciones"),
            tooltip=[alt.Tooltip("count():Q", title="Ejecuciones")],
        ), height=220)
    with right:
        st.subheader("Cobertura de requisitos")
        chart(alt.Chart(generated.dropna(subset=["cobertura"])).mark_bar(cornerRadiusEnd=4, color=SERIES[0]).encode(
            x=alt.X("cobertura:Q", bin=alt.Bin(extent=[0, 1], step=0.1), title="Requisitos obligatorios presentes en el CV"),
            y=alt.Y("count():Q", title="Ejecuciones"),
            tooltip=[alt.Tooltip("count():Q", title="Ejecuciones")],
        ), height=220)

    consistency = report.get("consistency") or {}
    if consistency:
        st.subheader("Consistencia entre repeticiones (Jaccard)")
        st.caption("Similitud promedio entre cada par de CV generados para la misma oferta: 1 = idénticos.")
        jac = pd.DataFrame([{"escenario": s, "dimensión": d, "jaccard": v}
                            for s, c in consistency.items() for d, v in c["jaccard"].items() if v is not None])
        if not jac.empty:
            heat = alt.Chart(jac).encode(x=alt.X("dimensión:N", title=None), y=alt.Y("escenario:N", title=None))
            chart(alt.layer(
                heat.mark_rect(stroke="white", strokeWidth=2).encode(
                    color=alt.Color("jaccard:Q", title="Jaccard", scale=alt.Scale(domain=[0, 1], range=["#cce3fd", "#0e3d7e"])),
                    tooltip=["escenario", "dimensión", alt.Tooltip("jaccard:Q", format=".2f")]),
                heat.mark_text(fontSize=13).encode(
                    text=alt.Text("jaccard:Q", format=".2f"),
                    color=alt.condition("datum.jaccard > 0.55", alt.value("white"), alt.value("#191919"))),
            ), height=40 * len(consistency) + 40)
        table_view(pd.DataFrame([{"escenario": s, "ejecuciones": c["runs"], "salidas": c["outputs"],
                                  **{f"jaccard_{k}": v for k, v in c["jaccard"].items()},
                                  "estabilidad_veredicto": c["verdict_stability"],
                                  "latencia_std": (c["seconds"] or {}).get("std")} for s, c in consistency.items()]))


# --- Errores -----------------------------------------------------------------------------------

with tabs[4]:
    st.header("Errores")
    errs = report["errors"]
    cols = st.columns(4)
    cols[0].metric("Nodos con error", f"{errs['node_errors']} de {errs['node_events']}")
    cols[1].metric("Recuperados en el nodo", errs["recovered"], help="El nodo absorbió el fallo y la ejecución siguió")
    cols[2].metric("Fallos de modelos", errs.get("model_failures", 0), help="Incluye los que resolvió el modelo de respaldo")
    cols[3].metric("Cupo diario agotado", errs.get("daily_quota_hits", 0))

    failing = nodes[nodes["categoria_error"].notna()]
    left, right = st.columns(2)
    for column, field, title in ((left, "categoria_error", "Por categoría"), (right, "nodo", "Por nodo")):
        with column:
            st.subheader(title)
            if failing.empty:
                st.info("Sin errores con estos filtros.")
                continue
            chart(alt.Chart(failing).mark_bar(cornerRadiusEnd=4, color="#dc3c3d").encode(
                y=alt.Y(f"{field}:N", sort="-x", title=None), x=alt.X("count():Q", title="Eventos"),
                tooltip=[field, alt.Tooltip("count():Q", title="Eventos")],
            ), height=200)
    failures = pd.DataFrame([{**f, "nodo": e["node"], "run_id": e["run_id"]}
                             for e in events for f in e.get("model_failures") or []])
    if not failures.empty:
        st.subheader("Fallos de modelos por modelo")
        chart(alt.Chart(failures).mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2).encode(
            y=alt.Y("model:N", title=None, axis=alt.Axis(labelLimit=260)), x=alt.X("count():Q", title="Fallos"),
            color=alt.Color("category:N", title="Categoría", scale=alt.Scale(range=SERIES)),
            tooltip=["model", "category", alt.Tooltip("count():Q", title="Fallos")],
        ), height=160)
        table_view(failures)
    table_view(failing, "Ver eventos con error")


# --- Traza de una ejecución --------------------------------------------------------------------------

with tabs[5]:
    st.header("Traza de una ejecución")
    labels = {f"{r.run_id} · {r.escenario if r.escenario != '-' else r.modo} · {r.resultado_es} · {r.segundos:.1f} s": r.run_id
              for r in runs.sort_values("inicio", ascending=False).itertuples()}
    run_id = labels[st.selectbox("Ejecución", list(labels))]
    trace = nodes[nodes["run_id"] == run_id].sort_values(["inicio", "fin"]).reset_index(drop=True)
    origin = trace["inicio"].min()
    trace["desde"] = (trace["inicio"] - origin).dt.total_seconds()
    trace["hasta"] = (trace["fin"] - origin).dt.total_seconds()
    trace["paso"] = [f"{i + 1:02d} {n}" + (f" #{int(a)}" if a == a and a and a > 1 else "")
                     for i, (n, a) in enumerate(zip(trace["nodo"], trace["intento"]))]
    trace["estado_es"] = trace["estado"].map({"ok": "ok", "paused": "en pausa", "error": "error"})
    st.caption("Cada barra va del inicio al fin del nodo, en segundos desde el inicio de la ejecución. "
               "Los puntos son pasos instantáneos (decisiones humanas); una pausa y su retoma aparecen como un hueco.")
    base = alt.Chart(trace).encode(
        y=alt.Y("paso:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        color=alt.Color("estado_es:N", title="Estado", scale=alt.Scale(
            domain=["ok", "en pausa", "error"], range=["#257de0", "#fbb315", "#dc3c3d"])),
        tooltip=["nodo", "estado_es", alt.Tooltip("segundos:Q", format=".2f"), "modelo", "tokens_entrada",
                 "tokens_salida", "intento", "categoria_error", "fallos_modelo"],
    )
    bars = base.mark_bar(cornerRadius=4, height=14).encode(
        x=alt.X("desde:Q", title="Segundos desde el inicio"), x2="hasta:Q")
    instants = base.transform_filter("datum.segundos < 0.05").mark_point(size=90, filled=True).encode(x="desde:Q")
    chart(bars + instants, height=max(200, 34 * len(trace)))
    st.subheader("Eventos")
    st.caption("Tal como están en audit.jsonl: el registro no guarda textos del CV ni de la oferta.")
    st.dataframe(pd.DataFrame([e for e in events if e["run_id"] == run_id]), width="stretch", hide_index=True)
