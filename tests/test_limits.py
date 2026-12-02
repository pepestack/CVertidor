from langchain_core.runnables import RunnableLambda

from cvertidor.llm import limits
from cvertidor.llm.providers import with_model_fallbacks


class DailyQuota(Exception):
    status_code = 429


class Unavailable(Exception):
    status_code = 503


def test_modelo_sin_cupo_diario_se_omite_y_el_anterior_reintenta(monkeypatch):
    monkeypatch.setattr(limits, "backoff", lambda attempt: 0)
    limits.reset()
    calls = []

    def exhausted(value):
        calls.append(value)
        raise DailyQuota("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel")

    chain = with_model_fallbacks([limits.guarded(RunnableLambda(exhausted), "principal"),
                                  limits.guarded(RunnableLambda(lambda v: f"ok {v}"), "respaldo")])
    with limits.collect_failures() as failures:
        assert chain.invoke(1) == "ok 1"
        assert chain.invoke(2) == "ok 2"
    # Después del primer 429 diario, el modelo principal ya no se llama
    assert calls == [1]
    assert limits.exhausted_models() == ["principal"]
    assert [(f["model"], f["category"], f["daily_quota"]) for f in failures] == [
        ("principal", "rate_limit", True), ("principal", "rate_limit", True)]

    # Con su único respaldo sin cupo, un modelo reintenta el 503 en vez de ceder
    outcomes = iter([Unavailable("503 UNAVAILABLE"), "ok"])

    def flaky(value):
        result = next(outcomes)
        if isinstance(result, Exception):
            raise result
        return result

    retrying = with_model_fallbacks([limits.guarded(RunnableLambda(flaky), "flaky", ["principal"], retries=2),
                                     limits.guarded(RunnableLambda(exhausted), "principal")])
    with limits.collect_failures() as failures:
        assert retrying.invoke(3) == "ok"
    assert [(f["model"], f["category"], f["retried"]) for f in failures] == [("flaky", "unavailable", True)]
    limits.reset()
