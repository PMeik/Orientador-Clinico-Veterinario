"""
sonda_vet.py — la capa hallazgo del proyecto veterinario.

Hereda el ESPIRITU de la sonda de Paridad (una capa separada que recorre un
eje de comparacion y revela un patron) pero con el eje correcto para este
estudio: RAG vs baseline. La sonda de Paridad comparaba un mismo derecho a
traves de jurisdicciones; esta compara un mismo caso a traves de dos
configuraciones de generacion, con y sin recuperacion.

NO reejecuta el modelo. Solo lee resultados.json (lo que produce motor.py) y
arma la matriz comparativa, ya que el hallazgo es si la recuperacion mueve la
aguja sobre el acierto de area (pregunta P1 del estudio).

Patron por caso:
- "ambos aciertan"   : RAG y baseline dan el area correcta
- "RAG rescata"      : baseline falla, RAG acierta  -> la recuperacion aporta
- "RAG confunde"     : baseline acierta, RAG falla  -> ruido de recuperacion
- "ambos fallan"     : ninguno da el area correcta

Uso:
    python sonda_vet.py
"""

import json
from collections import Counter
from pathlib import Path

ENTRADA = "resultados_agentico.json"


def patron(ok_rag: bool, ok_base: bool) -> str:
    if ok_rag and ok_base:
        return "ambos aciertan"
    if ok_rag and not ok_base:
        return "RAG rescata"
    if not ok_rag and ok_base:
        return "RAG confunde"
    return "ambos fallan"


def correr_sonda():
    data = json.loads(Path(ENTRADA).read_text(encoding="utf-8"))
    casos = data["casos"]

    filas = []
    for c in casos:
        ok_rag = c["rag"]["acierto"]
        ok_base = c["baseline"]["acierto"]
        filas.append({
            "caso": c["caso_id"],
            "area_real": c["area_confirmada"],
            "rag": c["rag"]["area_sugerida"],
            "base": c["baseline"]["area_sugerida"],
            "conf_rag": c["rag"]["confidence"],
            "patron": patron(ok_rag, ok_base),
        })

    # --- matriz ---
    print("=" * 86)
    print("MATRIZ DE HALLAZGO  —  RAG vs baseline (acierto de area)")
    print("=" * 86)
    print(f"{'Caso':12s} | {'area real':15s} | {'RAG':15s} | {'baseline':15s} | Patron")
    print("-" * 86)
    for f in filas:
        mr = "OK" if f["rag"] == f["area_real"] else "X "
        mb = "OK" if f["base"] == f["area_real"] else "X "
        print(f"{f['caso']:12s} | {f['area_real']:15s} | "
              f"{str(f['rag']):12s}{mr} | {str(f['base']):12s}{mb} | {f['patron']}")

    # --- resumen ---
    n = len(filas)
    cuenta = Counter(f["patron"] for f in filas)
    ac_rag = sum(1 for f in filas if f["rag"] == f["area_real"])
    ac_base = sum(1 for f in filas if f["base"] == f["area_real"])

    print()
    print("=" * 86)
    print("RESUMEN DEL HALLAZGO")
    print("=" * 86)
    print(f"Casos:                {n}")
    print(f"Acierto RAG:          {ac_rag}/{n}  ({100*ac_rag/n:.0f}%)")
    print(f"Acierto baseline:     {ac_base}/{n}  ({100*ac_base/n:.0f}%)")
    print(f"Efecto neto RAG:      {ac_rag - ac_base:+d} casos\n")
    for p in ("ambos aciertan", "RAG rescata", "RAG confunde", "ambos fallan"):
        if cuenta.get(p):
            print(f"  {p:18s} {cuenta[p]}")

    print()
    rescates = [f["caso"] for f in filas if f["patron"] == "RAG rescata"]
    confusiones = [f["caso"] for f in filas if f["patron"] == "RAG confunde"]
    if rescates:
        print(f"La recuperacion aporto en: {', '.join(rescates)}")
    if confusiones:
        print(f"La recuperacion introdujo ruido en: {', '.join(confusiones)}")
    if not rescates and not confusiones:
        print("RAG y baseline coinciden en todos los casos (sin efecto diferencial observable).")


if __name__ == "__main__":
    correr_sonda()