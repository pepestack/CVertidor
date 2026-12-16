from cvertidor.graph.planning import (
    DEFAULT_PRIORITY,
    LOW_COVERAGE_PRIORITY,
    build_plan,
    cv_haystack,
    requirement_in_cv,
)
from cvertidor.schemas.job import JobRequirements

OFERTA_ES = "Buscamos Data Engineer con experiencia en Python y SQL para el equipo de datos del banco."
OFERTA_EN = "We are looking for a Data Engineer with experience in Python and SQL to join our data team."


def test_oferta_en_ingles_cambia_el_idioma_de_salida(sample_cv):
    # El modelo dijo 'es', pero el texto está en inglés: manda la detección
    job = JobRequirements(title="Data Engineer", must_have=["Python", "SQL"], language="es")
    plan = build_plan(sample_cv, job, OFERTA_EN)

    assert plan.output_language == "en"
    assert plan.cv_language == "es"
    assert plan.translate
    assert "Idioma de salida: inglés." in plan.instructions
    assert "Traduce el contenido del candidato del español al inglés." in plan.instructions


def test_cobertura_alta_prioriza_experiencia(sample_cv):
    job = JobRequirements(title="Data Engineer", must_have=["Python", "SQL", "DBT", "Kubernetes"])
    plan = build_plan(sample_cv, job, OFERTA_ES)

    assert plan.skill_coverage == 0.75
    assert plan.matched_requirements == ["Python", "SQL", "DBT"]
    assert plan.missing_requirements == ["Kubernetes"]
    assert plan.section_priority == DEFAULT_PRIORITY
    assert "no los agregues" in plan.instructions and "Kubernetes" in plan.instructions


def test_cobertura_baja_destaca_habilidades_y_formacion(sample_cv):
    job = JobRequirements(title="Frontend Developer", must_have=["React", "TypeScript", "CSS", "Python"])
    plan = build_plan(sample_cv, job, OFERTA_ES)

    assert plan.skill_coverage == 0.25
    assert plan.section_priority == LOW_COVERAGE_PRIORITY
    assert "habilidades transferibles" in plan.instructions


def test_coincidencia_de_requisitos(sample_cv):
    haystack = cv_haystack(sample_cv)
    assert requirement_in_cv("pipelines ELT", haystack)       # todas las palabras aparecen
    assert requirement_in_cv("ingeniería civil", haystack)    # sin importar tildes
    assert not requirement_in_cv("SQ", haystack)              # no coincide dentro de otra palabra
    assert not requirement_in_cv("Kubernetes", haystack)


def test_proyectos_cuentan_para_la_cobertura_y_el_orden(sample_cv):
    from cvertidor.schemas.cv import Project

    job = JobRequirements(title="Data Engineer", must_have=["Python", "SQL", "DBT", "Aplicación web"])
    assert build_plan(sample_cv, job, OFERTA_ES).skill_coverage == 0.75

    sample_cv.projects = [Project(name="Tesis", highlights=["Aplicación web de reservas en Flask"])]
    plan = build_plan(sample_cv, job, OFERTA_ES)
    assert plan.skill_coverage == 1.0
    assert plan.section_priority[:2] == ["work_history", "projects"]
    assert "proyectos" in plan.instructions

    # Más proyectos que cargos (CV de estudiante): los proyectos van primero
    sample_cv.work_history = sample_cv.work_history[:1]
    sample_cv.projects *= 2
    assert build_plan(sample_cv, job, OFERTA_ES).section_priority[0] == "projects"
