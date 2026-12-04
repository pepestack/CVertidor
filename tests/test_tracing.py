import json

from langchain_core.messages import AIMessage

from cvertidor import tracing
from cvertidor.schemas.cv import StandardCV


def test_sin_claves_no_hay_trazas_y_lo_enviado_va_sin_datos_personales(make_settings, monkeypatch):
    assert tracing.trace_config(make_settings(), "hilo", "run", "run") == {}

    monkeypatch.setattr(tracing, "_personal", set())
    cv = StandardCV(candidate_name="Ana Pérez Soto", email="ana.perez@correo.cl", phone="+56 9 8765 4321",
                    location="Valparaíso, Chile")
    state = {
        "cv_text": "Ana Pérez Soto, ana.perez@correo.cl",
        "parsed_cv": cv,
        "markdown": "# Ana Pérez Soto\nValparaíso, Chile | ana.perez@correo.cl | +56 9 8765 4321",
        "messages": [AIMessage("Listo, Ana Pérez Soto: escriba a ana.perez@correo.cl")],
        "generation_attempts": 2,
    }
    sent = json.dumps(tracing.redact(data=state), ensure_ascii=False)

    for personal in ("Ana Pérez Soto", "ana.perez@correo.cl", "8765", "Valparaíso"):
        assert personal not in sent
    redacted = json.loads(sent)
    assert redacted["cv_text"] == tracing.OMITTED
    assert redacted["generation_attempts"] == 2
    # El nombre, ya conocido, también se oculta en lo que se envíe después
    assert tracing.redact(data="Gracias, Ana Pérez Soto") == f"Gracias, {tracing.CANDIDATE}"
    # El esquema de una herramienta (function_calling) también tiene la clave, con un dict de valor
    schema = {"properties": {"candidate_name": {"type": "string"}, "location": {"type": "string"}}}
    assert tracing.redact(data=schema) == schema
