"""
verificar_evidencia.py — prueba de trazabilidad del evidence_snippet (Ctrl+F).

Para cada caso, confirma que el evidence_snippet que el sistema RAG dijo haber
copiado pueda encontrarse de verdad en los fragmentos que se le entregaron. Un
snippet que no se localiza es, por la regla antialucinacion del proyecto, una
cita sospechosa que hay que revisar a mano.

Hereda el corazon del verificador de Paridad (matching por capas), reconectado
al RAG veterinario: la fuente ya no son PDFs de leyes ni .txt de policies, sino
los fragmentos del top-k que el motor guarda dentro de resultados.json. Por eso
no necesita releer ningun PDF ni mapear jurisdicciones.

Capas de matching, de mas estricta a mas laxa:
  1. EXACTO       : el snippet aparece literal en los fragmentos.
  2. NORMALIZADO  : aparece tras colapsar espacios, bajar a minusculas y
                    quitar tildes (absorbe saltos de linea de PDF, mayusculas).
  3. FUZZY        : mejor solapamiento contiguo >= --umbral (default 0.85).
  4. NO_ENCONTRADO: ninguna de las anteriores -> SOSPECHOSO, revisar a mano.

Esto da una metrica de fidelidad calculable sin RAGAS ni la veterinaria:
el porcentaje de citas del sistema que son verificables contra su fuente.

Uso:
    python verificar_evidencia.py
    python verificar_evidencia.py --umbral 0.90
    python verificar_evidencia.py --csv detalle.csv
"""

import argparse
import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ENTRADA = "resultados_agentico.json"


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s)
                   if not unicodedata.combining(c))


def normalizar(s: str) -> str:
    """Colapsa espacios, baja a minusculas, quita tildes. Para matching robusto."""
    s = _strip_accents(s.lower())
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def mejor_overlap(snippet_norm: str, fuente_norm: str) -> float:
    """Fraccion del snippet cubierta por su corrida contigua mas larga en la fuente."""
    if not snippet_norm:
        return 0.0
    sm = SequenceMatcher(None, snippet_norm, fuente_norm, autojunk=False)
    match = sm.find_longest_match(0, len(snippet_norm), 0, len(fuente_norm))
    return match.size / len(snippet_norm)


def clasificar(snippet: str, fuente_raw: str, fuente_norm: str,
               umbral: float) -> tuple[str, float]:
    if not snippet or not snippet.strip():
        return "SIN_SNIPPET", 1.0
    if snippet in fuente_raw:
        return "EXACTO", 1.0
    snip_norm = normalizar(snippet)
    if snip_norm in fuente_norm:
        return "NORMALIZADO", 1.0
    ratio = mejor_overlap(snip_norm, fuente_norm)
    if ratio >= umbral:
        return "FUZZY", ratio
    return "NO_ENCONTRADO", ratio


def fuente_del_caso(caso: dict) -> str:
    """
    El texto contra el que se verifica la cita: la concatenacion de los
    fragmentos del top-k que el sistema efectivamente vio para este caso.
    """
    frags = caso.get("fragmentos_top_k", [])
    return "\n\n".join(f.get("texto", "") for f in frags)


def verificar(umbral: float) -> list[dict]:
    data = json.loads(Path(ENTRADA).read_text(encoding="utf-8"))
    filas = []
    for c in data["casos"]:
        snip = c["rag"].get("evidence_snippet")
        raw = fuente_del_caso(c)
        norm = normalizar(raw)
        estado, score = clasificar(snip, raw, norm, umbral)
        filas.append({
            "caso": c["caso_id"],
            "area": c["rag"].get("area_sugerida"),
            "fuente_citada": c["rag"].get("fuente"),
            "estado": estado,
            "score": round(score, 3),
            "snippet": snip,
        })
    return filas


def resumen(filas: list[dict]):
    con_snippet = [f for f in filas if f["estado"] != "SIN_SNIPPET"]
    cuenta = Counter(f["estado"] for f in filas)

    print("=" * 78)
    print("TRAZABILIDAD DEL EVIDENCE-SNIPPET  (prueba del Ctrl+F)")
    print("=" * 78)
    print(f"Casos totales:      {len(filas)}")
    print(f"Casos con cita:     {len(con_snippet)}")
    for est in ("EXACTO", "NORMALIZADO", "FUZZY", "NO_ENCONTRADO", "SIN_SNIPPET"):
        if cuenta.get(est):
            print(f"  {est:16s} {cuenta[est]}")
    print()

    sospechosos = [f for f in filas if f["estado"] == "NO_ENCONTRADO"]
    if sospechosos:
        print("SOSPECHOSOS — revisar a mano (cita no hallada en los fragmentos vistos):")
        print("-" * 78)
        for f in sospechosos:
            print(f'  {f["caso"]}  (area {f["area"]}, fuente {f["fuente_citada"]}, best={f["score"]})')
            print(f'      {f["snippet"]!r}')
        print()
    else:
        print("Todas las citas se localizaron en su fuente. Sin revision manual pendiente.")

    ok = sum(1 for f in con_snippet
             if f["estado"] in ("EXACTO", "NORMALIZADO", "FUZZY"))
    if con_snippet:
        print(f"Citas verificables: {ok}/{len(con_snippet)} "
              f"({100*ok/len(con_snippet):.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--umbral", type=float, default=0.85,
                    help="umbral de fuzzy match (0-1), default 0.85")
    ap.add_argument("--csv", default=None, help="ruta opcional para volcar el detalle")
    args = ap.parse_args()

    filas = verificar(args.umbral)
    resumen(filas)

    if args.csv:
        import csv
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["caso", "area", "fuente_citada",
                                              "estado", "score", "snippet"])
            w.writeheader()
            w.writerows(filas)
        print(f"\nDetalle escrito en {args.csv}")


if __name__ == "__main__":
    main()