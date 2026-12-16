from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from cvertidor import pipeline
from cvertidor.ingestion.pii import mask_pii
from cvertidor.pipeline import restore_contact
from cvertidor.schemas.cv import StandardCV

ORIGINAL = """Ana Pérez
Email: ana@empresa.cl | Tel: +56 9 1234 5678
LinkedIn: linkedin.com/in/ana-perez
Experiencia: Data Engineer en TechCorp (2021 - Presente)"""


def test_restore_contact_restaura_marcadores_y_descarta_lo_inventado():
    masked = mask_pii(ORIGINAL)
    email_token = next(t for t, v in masked.mapping.items() if v == "ana@empresa.cl")
    url_token = next(t for t, v in masked.mapping.items() if v.startswith("linkedin"))
    # Lo que devolvería un modelo: marcadores copiados y datos inventados
    parsed = StandardCV(
        candidate_name="Ana Pérez",
        email=email_token,
        phone="+56 9 XXXX XXXX",
        linkedin_url=f"https://{url_token}",
        portfolio_url="github.com/anaperez",
    )

    restored, removed = restore_contact(parsed, masked, ORIGINAL)

    assert restored.email == "ana@empresa.cl"
    assert restored.linkedin_url == "https://linkedin.com/in/ana-perez"
    assert restored.phone is None
    assert restored.portfolio_url is None
    assert len(removed) == 2


def _fake_structured(result: dict):
    return lambda *args, **kwargs: RunnableLambda(lambda _: result)


def test_generate_copia_contacto_del_cv_original(monkeypatch, make_settings):
    adapted = StandardCV(candidate_name="Otro Nombre", email="inventado@x.cl", professional_summary="Perfil")
    monkeypatch.setattr(pipeline, "get_structured_model",
                        _fake_structured({"parsed": adapted, "raw": AIMessage(content=""), "parsing_error": None}))
    original = StandardCV(candidate_name="Ana Pérez", email="ana@empresa.cl", location="Santiago")

    result, _ = pipeline.generate_adapted_cv("contexto", "oferta", original, make_settings())

    assert result.candidate_name == "Ana Pérez"
    assert result.email == "ana@empresa.cl"
    assert result.location == "Santiago"
    assert result.professional_summary == "Perfil"


def test_generate_conserva_los_cargos_originales(monkeypatch, make_settings, sample_cv):
    from cvertidor.schemas.cv import WorkExperience

    translated = StandardCV(candidate_name="x", work_history=[
        WorkExperience(company="Grupo Financiero e Inversiones del Pacífico S.A.", role="Data Process Controller"),
        WorkExperience(company="Empresa Inventada", role="CTO"),
    ])
    monkeypatch.setattr(pipeline, "get_structured_model",
                        _fake_structured({"parsed": translated, "raw": AIMessage(content=""), "parsing_error": None}))

    result, _ = pipeline.generate_adapted_cv("contexto", "oferta", sample_cv, make_settings())

    assert result.work_history[0].role == "Data Engineer & Controller de Procesos de Datos"
    # Una empresa que no está en el CV original no se toca aquí (la detecta la validación)
    assert result.work_history[1].role == "CTO"


def test_parse_cv_no_envia_contacto_al_modelo(monkeypatch, make_settings):
    seen = {}

    def fake_model(*args, **kwargs):
        def run(prompt_value):
            seen["prompt"] = prompt_value.to_string()
            return {"parsed": StandardCV(candidate_name="Ana Pérez"), "raw": AIMessage(content=""), "parsing_error": None}
        return RunnableLambda(run)

    monkeypatch.setattr(pipeline, "get_structured_model", fake_model)
    pipeline.parse_cv(ORIGINAL, make_settings())

    assert "ana@empresa.cl" not in seen["prompt"]
    assert "+56 9 1234 5678" not in seen["prompt"]
    assert "linkedin.com/in/ana-perez" not in seen["prompt"]
    assert "Data Engineer en TechCorp" in seen["prompt"]


def test_contexto_de_estudiante_y_recorte_de_vinetas(sample_cv):
    from cvertidor.graph.nodes import context_documents
    from cvertidor.pipeline import trim_bullets
    from cvertidor.rag.chunking import create_cv_documents
    from cvertidor.schemas.cv import Project

    def sections(cv):
        docs = create_cv_documents(cv)
        retrieved = [d for d in docs if d.metadata["section"] == "work_history"][:2]
        return [d.metadata["section"] for d in context_documents(docs, retrieved, cv, [])]

    # Con más cargos que proyectos el contexto es el recuperado más educación e idiomas
    sample_cv.projects = [Project(name="Tesis", highlights=["Flask"])]
    assert "projects" not in sections(sample_cv) and "technical_skills" not in sections(sample_cv)
    # CV de estudiante: todos sus proyectos y sus habilidades, aunque no pasen el filtro de similitud
    sample_cv.work_history = sample_cv.work_history[:1]
    sample_cv.projects *= 2
    assert sections(sample_cv).count("projects") == 2 and "technical_skills" in sections(sample_cv)

    sample_cv.work_history[0].responsibilities = [f"Tarea {x}" for x in "abcdefghij"]
    assert trim_bullets(sample_cv) == 6
    assert sample_cv.work_history[0].responsibilities == ["Tarea a", "Tarea b", "Tarea c", "Tarea d"]
