def test_modelos_por_rol_con_fallbacks(make_settings):
    settings = make_settings(generator_model="openrouter:a/b:free", generator_model_fallbacks=" c/d:free , ,google:gemini-x ")
    models, method = settings.role_models("generator")

    assert models == ["openrouter:a/b:free", "c/d:free", "google:gemini-x"]
    assert method is None


def test_job_hereda_modelos_del_parser(make_settings):
    settings = make_settings(parser_model="p/1", parser_model_fallbacks="p/2", parser_structured_method="json_mode")
    assert settings.role_models("job") == (["p/1", "p/2"], "json_mode")

    propio = make_settings(job_model="j/1", job_model_fallbacks="")
    assert propio.role_models("job") == (["j/1"], None)
