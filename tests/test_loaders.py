import pytest
from PIL import Image

from cvertidor.ingestion.loaders import DocumentLoadError, load_text


@pytest.fixture
def png(tmp_path):
    path = tmp_path / "foto.png"
    Image.new("RGB", (40, 40), color=(200, 30, 30)).save(path)
    return path


def test_pdf_extrae_texto_e_ignora_imagenes(tmp_path, png):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    pdf.cell(text="Sebastián Navarro - Data Engineer", new_x="LMARGIN", new_y="NEXT")
    pdf.image(str(png), w=20)
    pdf.cell(text="Habilidades: Python, SQL, DBT")
    pdf.add_page()
    pdf.cell(text="Educación: Universidad de Chile")
    path = tmp_path / "cv.pdf"
    pdf.output(str(path))

    text = load_text(path)

    assert "Sebastián Navarro - Data Engineer" in text
    assert "Habilidades: Python, SQL, DBT" in text
    assert "Educación: Universidad de Chile" in text


def test_pdf_escaneado_sin_texto_da_error_claro(tmp_path, png):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.image(str(png), w=100)
    path = tmp_path / "escaneado.pdf"
    pdf.output(str(path))

    with pytest.raises(DocumentLoadError, match="escaneado"):
        load_text(path)


def test_docx_con_tabla_e_imagen(tmp_path, png):
    from docx import Document

    document = Document()
    document.add_heading("Ana Pérez", level=1)
    document.add_picture(str(png))
    document.add_paragraph("Ingeniera de datos con experiencia en Python.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Experiencia"
    table.rows[0].cells[1].text = "TechCorp (2021 - Presente)"
    merged = document.add_table(rows=1, cols=2)
    merged.rows[0].cells[0].merge(merged.rows[0].cells[1]).text = "Idiomas: Español, Inglés"
    path = tmp_path / "cv.docx"
    document.save(path)

    text = load_text(path)

    assert text.splitlines()[0] == "Ana Pérez"
    assert "Ingeniera de datos con experiencia en Python." in text
    assert "Experiencia | TechCorp (2021 - Presente)" in text
    # Una celda combinada se lee una sola vez
    assert text.count("Idiomas: Español, Inglés") == 1
