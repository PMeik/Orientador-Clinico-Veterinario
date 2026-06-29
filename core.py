"""
core.py — el corazon del sistema de orientacion veterinaria (RAG).

Una sola funcion, orientar(), que recibe una anamnesis + los fragmentos de
conocimiento recuperados desde el corpus, y devuelve una SUGERENCIA de area
de afeccion clinica, fundamentada y trazable a su fuente. Es soporte no
autoritativo: sugiere donde mirar, no diagnostica ni reemplaza al veterinario.

Tambien expone orientar_baseline(), la linea base sin recuperacion: el mismo
modelo respondiendo solo desde su conocimiento parametrico, sin fragmentos.
Esa rama existe porque es la variable independiente del estudio (RAG vs sin RAG).

Antes de armar nada, corre este archivo directo (python core.py) para
confirmar que tu API key conecta.

NOTA DE REPRODUCIBILIDAD:
temperature=0.0 para maximizar consistencia entre corridas. La API de Anthropic
no expone `seed` y, segun su documentacion, ni a temperature=0 el resultado es
100% determinista (drift de punto flotante en GPU). temperature=0 es el control
disponible.
"""

import os
import json
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

MODELO_DEBUG = "claude-haiku-4-5-20251001"
MODELO_FINAL = "claude-sonnet-4-6"
UMBRAL_REVISION = 0.6
TEMPERATURA = 0.0

# Areas clinicas que el sistema puede sugerir. El sistema DEBE elegir de esta
# lista cerrada para que la sugerencia sea comparable contra el area confirmada
# del ground truth. Ajusta esta lista a los sistemas que cubre tu corpus.
AREAS_VALIDAS = [
    "cardiovascular",
    "respiratorio",
    "digestivo",
    "dermatologico",
    "neurologico",
    "musculoesqueletico",
    "urinario",
    "endocrino",
    "odontologico",
    "otro",
]


def _llamar(prompt: str, modelo: str = MODELO_DEBUG, max_tokens: int = 1000) -> str:
    resp = client.messages.create(
        model=modelo,
        max_tokens=max_tokens,
        temperature=TEMPERATURA,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


def _parsear_json(texto: str) -> dict:
    limpio = texto.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(limpio)
    except json.JSONDecodeError:
        return {
            "area_sugerida": None,
            "areas_secundarias": [],
            "fundamento": None,
            "evidence_snippet": None,
            "fuente": None,
            "confidence": 0.0,
            "needs_human_review": True,
            "_raw": texto,
        }


def _bloque_areas() -> str:
    return ", ".join(AREAS_VALIDAS)


def orientar(anamnesis: str, texto_fuente: str,
             modelo: str = MODELO_DEBUG) -> dict:
    """
    El orientador RAG.

    anamnesis:    el registro clinico del caso (motivo, historia, signos).
    texto_fuente: fragmentos de conocimiento recuperados desde el corpus.

    Devuelve area_sugerida (de AREAS_VALIDAS), areas_secundarias (otras a
    considerar, para mitigar la vision de tunel), fundamento, evidence_snippet
    (anclaje literal antialucinacion), fuente, confidence, needs_human_review.
    """
    prompt = f"""Eres un sistema de soporte clinico veterinario no autoritativo. NO diagnosticas ni reemplazas al veterinario. Tu tarea es orientar: a partir de una anamnesis, sugieres cual es el AREA de afeccion clinica mas probable a considerar, fundamentando tu sugerencia EXCLUSIVAMENTE en los fragmentos de conocimiento veterinario que se te entregan.

ANAMNESIS DEL CASO:
{anamnesis}

FRAGMENTOS DE CONOCIMIENTO RECUPERADOS DEL CORPUS:
{texto_fuente}

Sugiere el area de afeccion, eligiendo de esta lista cerrada: {_bloque_areas()}.
Ademas, para ayudar a contrastar y evitar el sesgo de fijarse en una sola hipotesis, sugiere hasta dos areas secundarias que tambien valga la pena considerar.

Responde SOLO con un objeto JSON, sin markdown, sin backticks, sin texto antes ni despues. Esquema exacto:

{{
  "area_sugerida": una de [{_bloque_areas()}],
  "areas_secundarias": [hasta dos areas de la lista, o lista vacia],
  "fundamento": "frase breve que explica por que, conectando los signos de la anamnesis con el conocimiento recuperado",
  "evidence_snippet": "extracto textual literal de maximo 15 palabras copiado de los fragmentos, o null",
  "fuente": "referencia al fragmento que respalda la sugerencia (ej. nombre de manual / frag N), o null",
  "confidence": un numero entre 0.0 y 1.0,
  "examenes_sugeridos": [
    {{
      "examen": "examen o estudio complementario que el caso justificaria (ej. radiografia toracica, hemograma, perfil bioquimico)",
      "motivo": "por que, en una frase breve",
      "evidence_snippet": "extracto textual literal de maximo 15 palabras copiado de los fragmentos que respalda este examen, o null",
      "fuente": "manual / frag N de donde sale, o null"
    }}
  ]
}}

Reglas:
- El evidence_snippet DEBE ser texto copiado literal de los fragmentos, no inventado.
- examenes_sugeridos es OPCIONAL: solo incluye examenes cuando algun fragmento recuperado los respalde explicitamente. Cada examen DEBE tener su evidence_snippet copiado literal del fragmento.
- Si ningun fragmento respalda un examen concreto, deja examenes_sugeridos como lista vacia. NO inventes examenes desde tu conocimiento general."""

    respuesta = _llamar(prompt, modelo=modelo)
    resultado = _parsear_json(respuesta)

    if "needs_human_review" not in resultado:
        conf = resultado.get("confidence", 0.0)
        resultado["needs_human_review"] = conf < UMBRAL_REVISION

    return resultado


def orientar_baseline(anamnesis: str, modelo: str = MODELO_DEBUG) -> dict:
    """
    Linea base SIN recuperacion. El mismo modelo, la misma tarea, pero sin
    fragmentos: responde solo desde su conocimiento parametrico. Es el control
    contra el cual se mide si la recuperacion aporta valor.
    """
    prompt = f"""Eres un sistema de soporte clinico veterinario no autoritativo. A partir de una anamnesis, sugieres cual es el AREA de afeccion clinica mas probable a considerar. Responde solo desde tu propio conocimiento.

ANAMNESIS DEL CASO:
{anamnesis}

Sugiere el area de afeccion, eligiendo de esta lista cerrada: {_bloque_areas()}.
Sugiere ademas hasta dos areas secundarias a considerar.

Responde SOLO con un objeto JSON, sin markdown, sin backticks. Esquema exacto:

{{
  "area_sugerida": una de [{_bloque_areas()}],
  "areas_secundarias": [hasta dos areas de la lista, o lista vacia],
  "fundamento": "frase breve que explica por que",
  "confidence": un numero entre 0.0 y 1.0
}}

Reglas:
- area_sugerida DEBE ser exactamente uno de los valores de la lista."""

    respuesta = _llamar(prompt, modelo=modelo)
    resultado = _parsear_json(respuesta)
    # La baseline no ancla en fuente: estos campos van nulos por diseno.
    resultado.setdefault("evidence_snippet", None)
    resultado.setdefault("fuente", None)
    if "needs_human_review" not in resultado:
        resultado["needs_human_review"] = resultado.get("confidence", 0.0) < UMBRAL_REVISION
    return resultado


if __name__ == "__main__":
    print("Probando orientador veterinario...\n")

    fuente_demo = """En el perro, la tos seca y persistente acompanada de
    intolerancia al ejercicio y un soplo sistolico a la auscultacion orienta
    hacia enfermedad cardiaca, en particular degeneracion mixomatosa de la
    valvula mitral, que cursa con congestion y edema pulmonar. El diagnostico
    se apoya en radiografia toracica y ecocardiografia."""

    anamnesis_demo = """Canino, 9 anos, raza pequena. Tos seca de tres semanas,
    intolerancia al ejercicio, soplo sistolico grado III/VI en apex izquierdo."""

    print("--- CON recuperacion (RAG) ---")
    print(json.dumps(orientar(anamnesis_demo, fuente_demo), indent=2, ensure_ascii=False))
    print("\n--- SIN recuperacion (baseline) ---")
    print(json.dumps(orientar_baseline(anamnesis_demo), indent=2, ensure_ascii=False))