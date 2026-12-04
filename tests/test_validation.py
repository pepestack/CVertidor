import json
import httpx
import pytest

from cvertidor.llm.decisions import DecisionError, evaluate_draft
from cvertidor.schemas.cv import Certification, WorkExperience
from cvertidor.validation.checks import run_checks, status_from_scores


def test_varios_cargos_en_una_misma_institucion(sample_cv):
    from cvertidor.pipeline import restore_roles

    inst = "Instituto Profesional Cordillera Austral"
    original = sample_cv.model_copy(update={"work_history": [
        WorkExperience(company=inst, role="Sistema de reservas", duration="Agosto 2026 – Presente", responsibilities=["Flask"]),
        WorkExperience(company=inst, role="Inventario en Java", duration="Marzo 2026 – Julio 2026", responsibilities=["Swing"]),
        WorkExperience(company=inst, role="Dashboard de ventas", duration="Septiembre 2025 – Diciembre 2025",
                       responsibilities=["Power BI"]),
    ]}, deep=True)

    # Antes, el cargo y las fechas se emparejaban solo por empresa: ganaba siempre el último cargo
    draft = original.model_copy(update={"work_history": [
        WorkExperience(company=inst, role="Reservation system", duration="Agosto 2026 – Presente", responsibilities=["Flask"]),
        WorkExperience(company=inst, role="Dashboard de ventas", duration="Septiembre 2025 – Diciembre 2025",
                       responsibilities=["Power BI"]),
    ]}, deep=True)
    restore_roles(draft, original)
    assert [w.role for w in draft.work_history] == ["Sistema de reservas", "Dashboard de ventas"]
    assert run_checks(draft, original, "es") == []

    # Fechas que no son de ningún cargo de esa institución siguen rechazándose
    draft.work_history[0].duration = "2024 – 2026"
    assert any("Las fechas" in issue for issue in run_checks(draft, original, "es"))


def test_chequeos_detectan_datos_fuera_del_cv_original(sample_cv):
    fiel = sample_cv.model_copy(deep=True)
    assert run_checks(fiel, sample_cv, "es") == []

    malo = sample_cv.model_copy(deep=True)
    malo.work_history[0].duration = "Marzo 2018 – Presente"
    malo.work_history[0].responsibilities.append("Redujo los costos en un 40% con un equipo de 20 personas.")
    malo.work_history.append(WorkExperience(company="Empresa Inventada", role="CTO"))
    malo.technical_skills = ["Python", "Kubernetes"]
    malo.certifications = [Certification(name="AWS Solutions Architect")]
    malo.interests = ["[EMAIL_1]"]
    issues = " | ".join(run_checks(malo, sample_cv, "es"))

    for expected in ("Empresa Inventada", "fechas", "Kubernetes", "AWS Solutions Architect", "'40'", "'20'", "marcadores"):
        assert expected in issues

    largo = sample_cv.model_copy(deep=True)
    largo.work_history[0].responsibilities = [f"Tarea {letra}" for letra in "abcde"]
    assert "máximo es 4" in " ".join(run_checks(largo, sample_cv, "es"))


def test_traduccion_de_habilidades_y_cifras_equivalentes(sample_cv):
    source = sample_cv.model_copy(deep=True)
    source.work_history[0].responsibilities.append("Disponibilidad de 99,9% en Excel Avanzado.")
    source.technical_skills = ["Python", "Excel Avanzado"]
    draft = source.model_copy(deep=True)
    draft.technical_skills = ["Python", "Advanced Excel"]
    draft.work_history[0].responsibilities = ["Achieved 99.9% availability in the data platform."]
    draft.professional_summary = "Data engineer with experience in the design of pipelines for the financial sector and the team."

    assert run_checks(draft, source, "en", translate=True) == []
    assert any("Advanced Excel" in i for i in run_checks(draft, source, "en", translate=False))
    assert any("idioma de salida" in i for i in run_checks(draft, source, "es"))

    # Experiencia que el modelo omitió y el código copió del original sin traducir: no cuenta para el idioma
    copied = ["Responsable del diseño y la operación de los procesos de datos del área de finanzas de la empresa.",
              "Coordinación con los equipos de negocio para la definición de los indicadores de la gerencia."]
    draft.work_history[0].responsibilities = list(copied)
    source.work_history[0].responsibilities += copied
    assert any("idioma de salida" in i for i in run_checks(draft, source, "en", translate=True))
    assert run_checks(draft, source, "en", translate=True, restored=copied) == []


@pytest.mark.parametrize(
    ("scores", "status"),
    [
        ({"inventa_datos": 0.025, "omite_requisitos": 0.003}, "approved"),
        ({"inventa_datos": 0.96, "omite_requisitos": 0.0}, "rejected"),
        ({"inventa_datos": 0.0, "omite_requisitos": 0.99}, "rejected"),
        ({"inventa_datos": 0.4, "omite_requisitos": 0.0}, "uncertain"),
        ({"inventa_datos": 0.0, "omite_requisitos": 0.5}, "uncertain"),
    ],
)
def test_umbrales(scores, status):
    assert status_from_scores(scores) == status


def _transport(*responses: tuple[int, dict], seen: list | None = None) -> httpx.MockTransport:
    """Responde en orden con cada (estado, cuerpo); el último se repite"""
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        status, payload = queue.pop(0) if len(queue) > 1 else queue[0]
        return httpx.Response(status, json=payload)
    return httpx.MockTransport(handler)


def test_cliente_de_decisiones(make_settings, monkeypatch):
    from cvertidor.llm import decisions, limits

    monkeypatch.setattr(limits, "backoff", lambda attempt: 0)
    answers = {name: {"type": "noul", "noul": 0.1} for name in ("inventa_datos", "omite_requisitos")}
    gemini = make_settings(model_rpm={})

    # Gemini (por defecto): un 503 se reintenta; el borrador va dentro del texto compartido
    seen = []
    result = evaluate_draft("contexto", ["Python"], "cv", gemini, transport=_transport(
        (503, {"error": "alta demanda"}), (200, {"answers": answers, "usage": {"total_input_tokens": 90}}), seen=seen))
    assert result.scores == {"inventa_datos": 0.1, "omite_requisitos": 0.1}
    assert (result.model, result.input_tokens, len(seen)) == ("gemini-decision-1", 90, 2)
    assert seen[0].url == decisions.GOOGLE_URL and seen[0].headers["x-goog-api-key"] == "g-prueba"
    body = json.loads(seen[0].content)
    assert body["model"] == "models/gemini-decision-1" and body["input"].endswith("Assistant output:\ncv")

    # OpenRouter (Respan) exige el estado como conversación
    seen = []
    result = evaluate_draft("contexto", ["Python"], "cv", make_settings(decision_model="respan/x", model_rpm={}),
                            transport=_transport((200, {"model": "respan/x", "answers": answers}), seen=seen))
    assert result.model == "respan/x"
    assert json.loads(seen[0].content)["state"]["output"] == {"role": "assistant", "content": "cv"}

    with pytest.raises(DecisionError) as error:
        evaluate_draft("c", [], "cv", gemini, transport=_transport((403, {"error": "clave"})))
    assert error.value.status_code == 403
    with pytest.raises(DecisionError, match="inesperada"):
        evaluate_draft("c", [], "cv", gemini, transport=_transport((200, {"answers": {"inventa_datos": {"type": "score"}}})))
    with pytest.raises(DecisionError, match="GOOGLE_API_KEY"):
        evaluate_draft("c", [], "cv", make_settings(google_api_key=None))


def test_seccion_de_proyectos(sample_cv):
    from cvertidor.pipeline import restore_roles
    from cvertidor.rag.chunking import create_cv_documents
    from cvertidor.rag.retrieval import format_docs
    from cvertidor.render import cv_to_html, cv_to_markdown
    from cvertidor.schemas.cv import Project

    original = sample_cv.model_copy(update={"projects": [
        Project(name="Sistema de reservas", organization="Instituto Austral", duration="Agosto 2026 – Presente",
                highlights=["Backend en Flask", "Despliegue en Render"]),
    ]}, deep=True)

    docs = [d for d in create_cv_documents(original) if d.metadata["section"] == "projects"]
    assert [d.metadata["sub_chunk_index"] for d in docs] == [0, 1]
    assert format_docs(docs) == ("--- Chunk (projects) ---\nProyecto: Sistema de reservas - Instituto Austral\n"
                                 "Duración: Agosto 2026 – Presente\nLogros:\n- Backend en Flask\n- Despliegue en Render")

    # El nombre traducido vuelve al original; el proyecto pasa los chequeos y se muestra en su sección
    draft = original.model_copy(deep=True)
    draft.projects[0].name = "Reservation system"
    restore_roles(draft, original)
    assert draft.projects[0].name == "Sistema de reservas"
    assert run_checks(draft, original, "es") == []
    assert "## Proyectos\n\n### Sistema de reservas - Instituto Austral (Agosto 2026 – Presente)" in cv_to_markdown(draft)
    assert "<h2>Projects</h2>" in cv_to_html(draft, lang="en")

    # Dos proyectos del mismo año: con los meses traducidos, las fechas siguen identificando a cada uno.
    # Una certificación traducida se identifica por emisor y fecha
    two = original.model_copy(deep=True)
    two.projects.append(Project(name="Inventario en Java", duration="Marzo 2026 – Julio 2026", highlights=["Swing"]))
    translated = two.model_copy(deep=True)
    translated.projects[0].name, translated.projects[0].duration = "Booking system", "August 2026 - Present"
    translated.projects[1].name, translated.projects[1].duration = "Java inventory", "March 2026 - July 2026"
    translated.certifications[0].name = "Professional Data Engineer (Google Cloud)"
    restore_roles(translated, two)
    assert [p.name for p in translated.projects] == ["Sistema de reservas", "Inventario en Java"]
    assert translated.certifications[0].name == two.certifications[0].name

    draft.projects.append(Project(name="App de delivery", duration="2023", highlights=[f"Tarea {x}" for x in "abcde"]))
    draft.projects[0].duration = "2021"
    draft.projects[0].highlights = [f"Tarea {x}" for x in "abcde"]
    issues = " | ".join(run_checks(draft, original, "es"))
    for expected in ("'App de delivery' no está", "Las fechas del proyecto", "máximo es 4"):
        assert expected in issues
