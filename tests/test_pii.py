from cvertidor.ingestion.pii import mask_pii, unmask


def test_enmascara_contacto_y_restaura():
    text = (
        "Correo: ana.perez@empresa.cl. Tel: +56 9 6123 4567, fijo (2) 2345 6789, móvil (+56) 9 8765 4321. RUT 12.345.678-K\n"
        "Sitio: ana-perez.github.io y ana.vercel.app/cv. Certificación de Scrum.org con Node.js.\n"
        "LinkedIn: linkedin.com/in/ana-perez, portafolio https://ana.dev/proyectos."
    )
    result = mask_pii(text)

    for value in ["ana.perez@empresa.cl", "+56 9 6123 4567", "(2) 2345 6789", "(+56) 9 8765 4321", "12.345.678-K",
                  "ana-perez.github.io", "ana.vercel.app/cv", "linkedin.com/in/ana-perez", "https://ana.dev/proyectos"]:
        assert value not in result.text
        assert value in result.mapping.values()
    # La puntuación final de la frase se conserva fuera del marcador
    assert result.text.startswith("Correo: [EMAIL_1]. Tel:")
    assert result.text.endswith("[URL_4].")
    # Un dominio suelto que no es un sitio personal se conserva
    assert "Scrum.org con Node.js" in result.text
    assert unmask(result.text, result.mapping) == text


def test_no_enmascara_fechas_ni_cifras():
    text = ("Ingeniería (2015 - 2020). Marzo 2022 – Presente. Redujo tiempos en un 40%. Ventas de 485,000.50 USD.\n"
            "Diciembre 2022\n2015 – 2019\nDiciembre 2022 2015 – 2019")
    assert mask_pii(text).text == text
