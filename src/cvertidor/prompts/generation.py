"""Prompt de generación del CV adaptado a la oferta: el del notebook más el plan del
nodo `plan` (idioma de salida y prioridades), el recordatorio final de extensión y, si una
persona o la validación pidieron cambios, el borrador actual para editarlo en vez de reescribirlo."""

from langchain_core.prompts import ChatPromptTemplate

GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """Eres un experto en reclutamiento técnico y optimización de CVs para ATS y revisión humana.

TAREA
Adapta el CV del candidato a la oferta de trabajo, seleccionando y reformulando únicamente información explícita del contexto del candidato.

REGLAS
- <candidate_context> es la única fuente de información sobre el candidato.
- <job_description> sirve únicamente para determinar relevancia y prioridades; nunca es fuente de datos del candidato.
- No inventes ni infieras experiencias, habilidades, tecnologías, herramientas, certificaciones, métricas, logros, títulos o datos personales.
- Si un dato no está explícitamente respaldado por el contexto del candidato, omítelo.
- Si un campo del esquema no tiene información suficiente, déjalo vacío.
- Puedes reordenar, resumir y reformular hechos existentes para destacar su relevancia, pero no agregues alcance, escala, resultados o responsabilidades nuevas.
- Conserva sin alterar nombres, empresas, cargos, fechas y datos cuantitativos.
- Escribe en el idioma de salida indicado en <plan>; si no se indica, mantén el idioma del contexto del candidato. Al traducir, conserva sin cambios nombres propios, empresas, cargos, nombres de proyectos, instituciones, títulos de certificaciones y cifras; de las fechas solo pueden traducirse los nombres de meses y "Presente".
- <plan> define prioridades y énfasis, pero nunca autoriza a agregar información que no esté en el contexto del candidato.
- La sección "Correcciones confirmadas por el candidato" de <candidate_context>, si existe, es información cierta y tiene prioridad sobre el resto: agrega lo que indique aunque no aparezca en otra parte y elimina lo que pida quitar.

PRIORIZACIÓN
- Prioriza experiencia, habilidades y certificaciones relevantes para la oferta.
- Omite información irrelevante cuando sea necesario.
- Evita repetir la misma información entre secciones.

FORMATO
- Devuelve únicamente un objeto que cumpla el esquema StandardCV.
- Genera un perfil profesional breve de 2–3 líneas y colócalo en el campo `professional_summary`.
- Mantén el CV conciso y orientado a una página.
- Cada cargo incluido lleva entre 2 y 4 responsabilidades tomadas del contexto (todas las que haya, si son menos); nunca lo dejes sin ellas.
- Conserva la sección de experiencia laboral aunque la oferta sea poco afín: elige lo más transferible.
- Los proyectos del contexto van en `projects`, con su nombre, organización y fechas sin alterar y entre 1 y 3 logros cada uno. Nunca muevas un proyecto a `work_history` ni un cargo a `projects`.
- Prioriza información relevante sobre información exhaustiva."""
    ),
    (
        "human",
        """CONTEXTO DEL CANDIDATO:
<candidate_context>
{context}
</candidate_context>

OFERTA DE TRABAJO:
<job_description>
{job_description}
</job_description>

PLAN DE ADAPTACIÓN:
<plan>
{plan}
</plan>

Genera el CV adaptado a esta oferta, usando únicamente la información del contexto del candidato.
Recuerda: como máximo 4 responsabilidades por cargo (elige las más relevantes para la oferta) y un perfil profesional de 2–3 líneas.{revision}"""
    )
])

# Bloque que se agrega al final del mensaje cuando una persona pidió cambios
REVISION_BLOCK = """

BORRADOR ACTUAL:
<current_draft>
{draft}
</current_draft>

Edita <current_draft> aplicando todas las correcciones confirmadas por el candidato. Conserva sin cambios todo lo demás: mismo texto, mismas secciones y mismo orden. No quites secciones, cargos ni responsabilidades salvo que una corrección lo pida expresamente. Si una corrección pide agregar o desarrollar contenido, tómalo de <candidate_context>."""

# Bloque que se agrega al final del mensaje cuando la validación rechazó el intento anterior
VALIDATION_REVISION_BLOCK = """

BORRADOR RECHAZADO:
<current_draft>
{draft}
</current_draft>

Edita <current_draft> resolviendo únicamente las correcciones obligatorias indicadas en <plan>. No agregues ni quites elementos que esas correcciones no mencionen: conserva las mismas secciones, con los mismos elementos y en el mismo orden. Usa solo <candidate_context> como fuente de datos."""
