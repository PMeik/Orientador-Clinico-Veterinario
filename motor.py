"""
motor.py — pipeline del RAG de orientacion veterinaria.
 
Por cada caso clinico:
  1. Recupera los k fragmentos mas parecidos a la anamnesis desde TODO el
     corpus (todos los manuales juntos en un solo pozo, no un manual fijado).
     Ahora el retrieval lo hace ChromaDB (ver vectorstore.py) en vez del
     cache manual en .npy/.json.
  2. Rama RAG: pasa anamnesis + fragmentos al orientador -> area sugerida.
  3. Rama baseline: pasa solo la anamnesis (sin fragmentos) -> area sugerida.
  4. Compara cada area sugerida contra el area_confirmada del caso.
  5. Guarda todo en resultados.json e imprime el acierto de cada rama.
 
El corpus unico es lo que permite que el sistema SUGIERA el area: para decir
"esto parece cardiovascular" tiene que poder ver fragmentos de cardiologia
aunque la anamnesis no lo nombre. Fijar un manual por caso anularia el experimento.
"""
 
import json
import time
import glob
import os
from pathlib import Path
 
from embeddings import modelo, K_VECINOS
from core import orientar, orientar_baseline, MODELO_DEBUG, MODELO_FINAL
from vectorstore import obtener_coleccion, recuperar_k_chroma
 
 
# Carpeta local donde estan los PDF del corpus. Soltar un PDF nuevo aca
# y volver a correr basta: se descubre y etiqueta solo.
CARPETA_MANUALES = r"D:\proyectos\pdfs\documentos"
 
 
def contar_manuales(carpeta: str) -> int:
    """Cuenta los PDFs de la carpeta, solo para reportar en el _meta del resultado."""
    return len(glob.glob(os.path.join(carpeta, "*.pdf")))
 
CASOS_PATH = "data/casos.json"
SALIDA = "resultados.json"
 
MODELO = MODELO_FINAL   # cambia a MODELO_FINAL para la corrida final
K = K_VECINOS
 
 
def cargar_casos(ruta: str = CASOS_PATH) -> list[dict]:
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)["casos"]
 
 
def texto_anamnesis(caso: dict) -> str:
    """Aplana la anamnesis estructurada a texto para embeber y para el prompt."""
    a = caso["anamnesis"]
    if isinstance(a, str):
        return a
    return (f"Motivo de consulta: {a.get('motivo_consulta','')}\n"
            f"Historia: {a.get('historia','')}\n"
            f"Signos: {a.get('signos','')}")
 
 
def contexto_para_orientador(fragmentos: list[dict]) -> str:
    bloques = []
    for f in fragmentos:
        bloques.append(f"--- {f['manual']} / frag {f['fragmento']} ---\n{f['texto']}")
    return "\n\n".join(bloques)
 
 
def acierto(area_sugerida, area_confirmada) -> bool:
    if not area_sugerida:
        return False
    return area_sugerida.strip().lower() == area_confirmada.strip().lower()
 
 
def correr_motor():
    print("Preparando corpus (ChromaDB)...")
    coleccion = obtener_coleccion(CARPETA_MANUALES)
    print(f"Fragmentos en la coleccion: {coleccion.count()}\n")
 
    casos = cargar_casos()
    print(f"Cargados {len(casos)} casos.\n")
 
    # Embebemos TODAS las anamnesis de una sola vez (batch), como en la
    # version original, en vez de una por una dentro del loop.
    anamnesis_textos = [texto_anamnesis(c) for c in casos]
    print("Embebiendo anamnesis...")
    anam_emb = modelo.encode(anamnesis_textos, show_progress_bar=False, convert_to_numpy=True)
    print()
 
    resultados = []
    print(f"Corriendo {len(casos)} casos (RAG + baseline cada uno)\n")
 
    for idx, caso in enumerate(casos):
        anam_txt = anamnesis_textos[idx]
        print(f"[{caso['id']}] area real = {caso['area_confirmada']}")
 
        # Retrieval global contra todo el corpus, ahora via Chroma
        # (le pasamos el embedding ya calculado, no recalcula nada)
        top_k = recuperar_k_chroma(coleccion, k=K, query_embedding=anam_emb[idx].tolist())
        contexto = contexto_para_orientador(top_k)
 
        # Rama RAG
        t0 = time.time()
        try:
            r_rag = orientar(anam_txt, contexto, modelo=MODELO)
        except Exception as e:
            r_rag = {"area_sugerida": None, "_error": str(e), "confidence": 0.0}
        dt_rag = time.time() - t0
 
        # Rama baseline (sin recuperacion)
        t0 = time.time()
        try:
            r_base = orientar_baseline(anam_txt, modelo=MODELO)
        except Exception as e:
            r_base = {"area_sugerida": None, "_error": str(e), "confidence": 0.0}
        dt_base = time.time() - t0
 
        ok_rag = acierto(r_rag.get("area_sugerida"), caso["area_confirmada"])
        ok_base = acierto(r_base.get("area_sugerida"), caso["area_confirmada"])
 
        print(f"   RAG      -> {r_rag.get('area_sugerida')}  {'OK' if ok_rag else 'X'}  (conf {r_rag.get('confidence')}, {dt_rag:.1f}s)")
        print(f"   baseline -> {r_base.get('area_sugerida')}  {'OK' if ok_base else 'X'}  (conf {r_base.get('confidence')}, {dt_base:.1f}s)\n")
 
        resultados.append({
            "caso_id": caso["id"],
            "area_confirmada": caso["area_confirmada"],
            "rag": {
                "area_sugerida": r_rag.get("area_sugerida"),
                "areas_secundarias": r_rag.get("areas_secundarias"),
                "fundamento": r_rag.get("fundamento"),
                "evidence_snippet": r_rag.get("evidence_snippet"),
                "fuente": r_rag.get("fuente"),
                "confidence": r_rag.get("confidence"),
                "acierto": ok_rag,
                "needs_human_review": r_rag.get("needs_human_review"),
                "examenes_sugeridos": r_rag.get("examenes_sugeridos", []),
            },
            "baseline": {
                "area_sugerida": r_base.get("area_sugerida"),
                "areas_secundarias": r_base.get("areas_secundarias"),
                "fundamento": r_base.get("fundamento"),
                "confidence": r_base.get("confidence"),
                "acierto": ok_base,
            },
            "fragmentos_top_k": [{"manual": f["manual"], "fragmento": f["fragmento"],
                                  "score": round(f["score"], 4),
                                  "texto": f["texto"]} for f in top_k],
        })
 
    payload = {
        "_meta": {
            "modelo": MODELO,
            "modelo_embeddings": "paraphrase-multilingual-mpnet-base-v2",
            "k_vecinos": K,
            "n_manuales": contar_manuales(CARPETA_MANUALES),
            "n_fragmentos": coleccion.count(),
            "n_casos": len(casos),
            "vector_store": "chromadb",
        },
        "casos": resultados,
    }
    Path(SALIDA).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
 
    n = len(resultados)
    ac_rag = sum(1 for r in resultados if r["rag"]["acierto"])
    ac_base = sum(1 for r in resultados if r["baseline"]["acierto"])
    print("=" * 60)
    print("RESUMEN")
    print("=" * 60)
    print(f"Casos:              {n}")
    print(f"Acierto RAG:        {ac_rag}/{n}  ({100*ac_rag/n:.0f}%)")
    print(f"Acierto baseline:   {ac_base}/{n}  ({100*ac_base/n:.0f}%)")
    print(f"\nResultados en: {SALIDA}")
 
 
if __name__ == "__main__":
    correr_motor()