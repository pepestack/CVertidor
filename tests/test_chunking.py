from langchain_core.documents import Document

from cvertidor.rag.chunking import create_cv_documents, make_doc_id


def test_make_doc_id_es_determinista_y_depende_de_la_coleccion():
    doc = Document(page_content="texto", metadata={"candidate_id": "ana", "section": "education"})
    assert make_doc_id("coleccion_a", doc) == make_doc_id("coleccion_a", doc)
    assert make_doc_id("coleccion_a", doc) != make_doc_id("coleccion_b", doc)


def test_un_chunk_por_responsabilidad_con_encabezado_del_cargo(sample_cv):
    docs = create_cv_documents(sample_cv)
    work = [d for d in docs if d.metadata["section"] == "work_history"]
    first_role = [d for d in work if d.metadata["role"].startswith("Data Engineer")]

    assert len(first_role) == 2
    assert [d.metadata["sub_chunk_index"] for d in first_role] == [0, 1]
    for doc in first_role:
        assert doc.page_content.startswith("Candidato: Sebastián Alejandro Navarro Paredes\nRol: Data Engineer")
        assert "\nResponsabilidades:\n- " in doc.page_content
