import httpx
import openai
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from cvertidor.llm import providers
from cvertidor.llm.providers import (
    OPENROUTER_BASE_URL,
    ModelConfigError,
    ModelSpec,
    build_chat_model,
    get_structured_model,
    resolve_structured_method,
)


def rate_limit_error() -> openai.RateLimitError:
    request = httpx.Request("POST", f"{OPENROUTER_BASE_URL}/chat/completions")
    return openai.RateLimitError("rate limited", response=httpx.Response(429, request=request), body=None)


def test_openrouter_usa_chat_openai_con_la_url_de_openrouter(make_settings):
    model = build_chat_model(ModelSpec("openrouter", "a/b:free"), "generator", make_settings())

    assert type(model).__name__ == "ChatOpenAI"
    assert model.model_name == "a/b:free"
    assert model.openai_api_base == OPENROUTER_BASE_URL
    assert model.max_tokens == 8192
    assert model.temperature == 0.1
    assert model.max_retries == 3
    assert model.extra_body == {"reasoning": {"enabled": False}}


def test_google_traduce_el_razonamiento_a_thinking_level(make_settings):
    assert providers.google_thinking_level("parser") == "minimal"
    assert providers.google_thinking_level("generator") == "minimal"
    assert providers.google_thinking_level("refiner") == "low"

    model = build_chat_model(ModelSpec("google", "gemini-x"), "generator", make_settings())
    assert model.thinking_level == "minimal"


def test_kostra_compatible_con_openai_y_sin_razonamiento_en_extraccion(make_settings):
    settings = make_settings(kostra_api_key="k-prueba")
    parser = build_chat_model(ModelSpec.parse("kostra:deepseek-v4.1-flash-1017"), "parser", settings)
    assert (parser.model_name, parser.openai_api_base) == ("deepseek-v4.1-flash-1017", "https://ai.kostra.cloud/v1")
    # Kostra razona al máximo si no se indica: la extracción lo desactiva y el agente usa poco
    assert parser.reasoning_effort == "none"
    assert build_chat_model(ModelSpec("kostra", "m"), "refiner", settings).reasoning_effort == "low"
    assert resolve_structured_method(ModelSpec("kostra", "m")) == "function_calling"
    with pytest.raises(ModelConfigError, match="KOSTRA_API_KEY"):
        build_chat_model(ModelSpec("kostra", "m"), "parser", make_settings())


class _Salida(BaseModel):
    valor: str


class FakeChatModel:
    """Modelo mínimo que registra el método de salida estructurada que recibe"""

    def __init__(self, name: str, fails: bool, calls: list):
        self.name, self.fails, self.calls = name, fails, calls

    def with_structured_output(self, schema, **kwargs):
        self.calls.append((self.name, kwargs.get("method")))

        def run(_):
            if self.fails:
                raise rate_limit_error()
            return {"parsed": schema(valor=self.name), "raw": None, "parsing_error": None}

        return RunnableLambda(run)


def test_structured_model_usa_el_metodo_de_cada_modelo_y_cae_al_fallback(make_settings, monkeypatch):
    calls: list = []
    retries = {}

    def fake_build(spec, role, settings, max_retries=None, capabilities=None):
        retries[spec.model] = max_retries
        return FakeChatModel(spec.model, fails=spec.model == "principal", calls=calls)

    monkeypatch.setattr(providers, "build_chat_model", fake_build)
    settings = make_settings(parser_model="openrouter:principal", parser_model_fallbacks="openrouter:respaldo")
    caps = {"principal": frozenset({"structured_outputs"}), "respaldo": frozenset({"tools", "structured_outputs"})}

    result = get_structured_model("parser", _Salida, settings=settings, capabilities=caps).invoke("cv")

    assert result == _Salida(valor="respaldo")
    assert calls == [("principal", "json_schema"), ("respaldo", "function_calling")]
    # El principal no reintenta (cede al respaldo); el último usa los reintentos configurados
    assert retries == {"principal": 0, "respaldo": None}


def test_salida_invalida_pasa_al_siguiente_modelo(make_settings, monkeypatch):
    class InvalidThenValid(FakeChatModel):
        def with_structured_output(self, schema, **kwargs):
            if self.name == "principal":
                # Responde, pero sin cumplir el esquema (ej. 'none' donde va una lista)
                return RunnableLambda(lambda _: {"parsed": None, "raw": AIMessage(content=""), "parsing_error": "list_type"})
            return super().with_structured_output(schema, **kwargs)

    monkeypatch.setattr(providers, "build_chat_model",
                        lambda spec, role, settings, max_retries=None, capabilities=None: InvalidThenValid(spec.model, False, []))
    settings = make_settings(generator_model="principal", generator_model_fallbacks="respaldo")

    result = get_structured_model("generator", _Salida, include_raw=True, settings=settings, capabilities={}).invoke("x")
    assert result["parsed"] == _Salida(valor="respaldo")
