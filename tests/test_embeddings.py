from langchain_core.embeddings import DeterministicFakeEmbedding

from cvertidor.llm import embeddings as emb
from cvertidor.llm.providers import ModelSpec


def test_slug_de_colecciones():
    assert emb.embedding_slug(ModelSpec("openrouter", "nvidia/nemotron-3.5-embed-1b:free")) == "nemotron_3_5_embed_1b"
    # El nombre de la colección no debe cambiar: obligaría a indexar de nuevo
    assert emb.embedding_slug(ModelSpec("google", "models/gemini-embedding-2")) == "google"


def test_cae_a_minilm_si_el_proveedor_falla(make_settings, monkeypatch):
    class Broken:
        def embed_query(self, text):
            raise ConnectionError("sin red")

    local = DeterministicFakeEmbedding(size=8)
    monkeypatch.setattr(emb, "build_embeddings", lambda spec, settings: Broken())

    info = emb.get_embeddings(make_settings(), fallback_factory=lambda: local)

    assert info.embeddings is local
    assert info.slug == "minilm"
    assert info.is_fallback
