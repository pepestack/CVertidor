from cvertidor import cli
from cvertidor.llm import check
from cvertidor.llm.check import describe_error


class _GoogleClientError(Exception):
    """Imita google.genai.errors.ClientError (usa `code`, no `status_code`)"""
    code = 429


def test_codigo_de_error_de_google_envuelto_por_langchain():
    try:
        try:
            raise _GoogleClientError("429 RESOURCE_EXHAUSTED. Quota exceeded")
        except _GoogleClientError as inner:
            raise RuntimeError("Error calling model 'gemini-3.1-flash-lite'") from inner
    except RuntimeError as wrapped:
        error = wrapped

    assert check.error_status(error) == 429
    assert check.error_status(RuntimeError("429 RESOURCE_EXHAUSTED")) == 429
    assert check.error_status(ValueError("x")) is None
    assert describe_error(error) == "límite de uso alcanzado (429), reintente más tarde"


def test_cli_proveedor_saturado_no_muestra_traza(monkeypatch, capsys, tmp_path):
    from cvertidor.graph import runner

    (tmp_path / "cv.txt").write_text("x" * 60, encoding="utf-8")
    (tmp_path / "job.txt").write_text("y" * 40, encoding="utf-8")

    def raise_503(*args, **kwargs):
        raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")

    monkeypatch.setattr(runner, "run_agent", raise_503)

    assert cli.main(["run", "--cv", str(tmp_path / "cv.txt"), "--job", str(tmp_path / "job.txt")]) == 3
    assert "no está disponible ahora (503" in capsys.readouterr().out
