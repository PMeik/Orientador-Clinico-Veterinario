"""
agente.py — capa agentica sobre el orientador RAG.

Agrega un VALIDADOR DE FUNDAMENTACION (inspirado en el token ISSUP de SELF-RAG,
Asai et al. 2023) implementado via prompting, no via entrenamiento: usa el mismo
LLM para criticar si la orientacion producida por el RAG esta realmente
respaldada por los fragmentos recuperados.

--- CAMBIO DE DISENO (tras la corrida del subconjunto) ---
La version anterior, ante bajo respaldo, REINTENTABA reorientando sobre el mismo
contexto. Esa corrida mostro que eso ROMPE aciertos: en areas sin cobertura de
corpus, el modelo acertaba por conocimiento propio en el intento 1, y el
reintento lo empujaba a agarrarse de fragmentos ruidosos y cambiar a un area
equivocada (7 de 10 reintentos rompieron un acierto).

Conclusion: cuando el validador dice "sin respaldo", eso NO significa "el area
esta mal". Significa "el corpus no puede confirmar esta area". La respuesta
correcta a eso no es cambiar el area, es MANTENERLA, bajar la confianza y marcar
revision humana. Esto es coherente con el caracter no autoritativo del sistema:
el sistema avisa "ojo, esto no lo puedo fundamentar en el corpus", y el
veterinario decide.

El reintento que CAMBIA de area solo tiene sentido cuando podemos dar MEJOR
evidencia (reintento guiado por area, que requiere Chroma con metadato de area).
Eso queda para el paso siguiente. Aca el validador NO cambia el area.

REGLA CLAVE tomada de SELF-RAG: el validador juzga SOLO si la evidencia sostiene
la afirmacion, sin usar conocimiento externo. No decide si el area es
clinicamente correcta; decide si los fragmentos la respaldan. Son cosas distintas.

Este archivo NO modifica core.py: importa y reutiliza orientar().
"""

import json
from core import _llamar, _parsear_json, MODELO_DEBUG, UMBRAL_REVISION, _bloque_areas, orientar


NIVELES_VALIDOS = {"totalmente", "parcialmente", "sin_respaldo"}

# Cuanto se penaliza la confianza segun el respaldo hallado.
# No cambia el area; solo comunica menor certeza y dispara revision humana.
PENALIZACION_CONFIANZA = {
    "totalmente": 0.0,
    "parcialmente": 0.20,
    "sin_respaldo": 0.40,
}


def validar_fundamentacion(area_sugerida: str,
                           evidence_snippet: str,
                           texto_fuente: str,
                           modelo: str = MODELO_DEBUG) -> dict:
    """
    El validador (ISSUP via prompting).

    Juzga si el area_sugerida y su evidence_snippet estan respaldados por los
    fragmentos (texto_fuente). Devuelve un nivel de la escala de 3 y una razon.

    NO usa conocimiento externo: solo compara la afirmacion contra la evidencia.
    NO juzga si el area es clinicamente correcta.
    """
    prompt = f"""Eres un verificador de fundamentacion. Tu unica tarea es juzgar si una afirmacion esta respaldada por una evidencia dada. NO uses conocimiento externo: no evalues si la afirmacion es clinicamente correcta, solo si la EVIDENCIA la sostiene.

AFIRMACION A VERIFICAR:
El area de afeccion sugerida es "{area_sugerida}".
Extracto de evidencia que el sistema dice haber usado: "{evidence_snippet}"

EVIDENCIA DISPONIBLE (fragmentos recuperados del corpus):
{texto_fuente}

Usa esta escala de respaldo:
- "totalmente": la evidencia contiene informacion que sostiene directamente el area sugerida. El extracto citado aparece en la evidencia (literal o casi literal) y es pertinente al area.
- "parcialmente": la evidencia se relaciona con el area pero el respaldo es debil, indirecto o incompleto, o el extracto citado no se encuentra tal cual en la evidencia aunque el tema si aparezca.
- "sin_respaldo": la evidencia no sostiene el area sugerida, es irrelevante, la contradice, o el extracto citado no proviene de la evidencia.

Responde SOLO con un objeto JSON, sin markdown, sin backticks:

{{
  "nivel_respaldo": uno de ["totalmente", "parcialmente", "sin_respaldo"],
  "razon": "frase breve que explica por que, referida solo a la relacion afirmacion-evidencia",
  "snippet_hallado": true si el extracto citado aparece en la evidencia, false si no
}}"""

    respuesta = _llamar(prompt, modelo=modelo, max_tokens=400)
    resultado = _parsear_json(respuesta)

    nivel = str(resultado.get("nivel_respaldo", "")).strip().lower()
    if nivel not in NIVELES_VALIDOS:
        nivel = "sin_respaldo"

    return {
        "nivel_respaldo": nivel,
        "razon": resultado.get("razon"),
        "snippet_hallado": resultado.get("snippet_hallado"),
    }


def orientar_agentico(anamnesis: str, texto_fuente: str,
                      modelo: str = MODELO_DEBUG) -> dict:
    """
    Orquesta: orientar -> validar -> ajustar confianza (SIN cambiar el area).

    El area sugerida es SIEMPRE la del orientador RAG. El validador solo
    modula la confianza y la marca de revision segun cuan bien el corpus
    respalde esa area. Nunca la reemplaza.

    Devuelve el mismo dict que core.orientar(), con:
      - confidence posiblemente reducida segun el respaldo,
      - needs_human_review = True si el respaldo no es pleno,
      - una traza "_agentico" con lo que evaluo el validador.
    """
    # --- Orientacion RAG (reutiliza core.orientar sin tocarlo) ---
    resultado = orientar(anamnesis, texto_fuente, modelo=modelo)
    area = resultado.get("area_sugerida")
    conf_original = resultado.get("confidence", 0.0) or 0.0

    # --- Validacion de fundamentacion ---
    val = validar_fundamentacion(
        area, resultado.get("evidence_snippet"), texto_fuente, modelo=modelo
    )
    nivel = val["nivel_respaldo"]

    # --- Ajuste de confianza SEGUN respaldo (no se toca el area) ---
    conf_ajustada = max(0.0, round(conf_original - PENALIZACION_CONFIANZA[nivel], 2))
    resultado["confidence"] = conf_ajustada

    # Si el respaldo no es pleno, marcar revision humana. Ademas respetamos el
    # umbral original: si la confianza ajustada cae por debajo, tambien se marca.
    if nivel != "totalmente" or conf_ajustada < UMBRAL_REVISION:
        resultado["needs_human_review"] = True

    resultado["_agentico"] = {
        "nivel_respaldo": nivel,
        "razon_validador": val["razon"],
        "snippet_hallado": val["snippet_hallado"],
        "confidence_original": conf_original,
        "confidence_ajustada": conf_ajustada,
        "area_mantenida": area,   # se deja explicito que el area NO cambio
        "reintentos": 0,          # este validador ya no reintenta
    }
    return resultado


if __name__ == "__main__":
    print("Probando validador (version que NO cambia el area)...\n")

    anamnesis_demo = ("Motivo de consulta: Tos seca de tres semanas.\n"
                      "Historia: Canino, 9 anos, raza pequena.\n"
                      "Signos: soplo sistolico grado III/VI en apex izquierdo, "
                      "intolerancia al ejercicio.")

    fuente_buena = ("--- ManualCardio / frag 12 ---\n"
                    "La tos seca con soplo sistolico apical y intolerancia al "
                    "ejercicio en razas pequenas geriatricas orienta a "
                    "degeneracion mixomatosa de la valvula mitral.")

    fuente_irrelevante = ("--- ManualDermato / frag 88 ---\n"
                          "El prurito por pulgas se trata con antiparasitarios "
                          "y control ambiental del ectoparasito.")

    print("=== Evidencia que SI respalda (confianza intacta, sin revision) ===")
    r1 = orientar_agentico(anamnesis_demo, fuente_buena)
    print("area:", r1.get("area_sugerida"), "| conf:", r1.get("confidence"),
          "| revision:", r1.get("needs_human_review"))
    print(json.dumps(r1.get("_agentico"), indent=2, ensure_ascii=False))

    print("\n=== Evidencia irrelevante (mantiene area, baja confianza, marca revision) ===")
    r2 = orientar_agentico(anamnesis_demo, fuente_irrelevante)
    print("area:", r2.get("area_sugerida"), "| conf:", r2.get("confidence"),
          "| revision:", r2.get("needs_human_review"))
    print(json.dumps(r2.get("_agentico"), indent=2, ensure_ascii=False))
