"""
motor_agentico.py — pipeline agentico del RAG de orientacion veterinaria,
                    ahora sobre ChromaDB.

Gemelo agentico del motor.py (version Chroma de tu amiga). Misma recuperacion
(via vectorstore.py), pero en la generacion usa orientar_agentico() con el
validador de fundamentacion, en vez de orientar() a secas.

El validador NO cambia el area: mantiene la del RAG, ajusta la confianza y marca
revision segun cuan bien el corpus respalde esa area (ver agente.py).

Se mantiene separado de motor.py para conservar la linea base comparable.

MODO SUBCONJUNTO: por defecto corre solo los casos "duros" para iterar barato.
Para los 90, pon SUBCONJUNTO = None.

Salida:
  - resultados_agentico_subset.json  (modo subconjunto)
  - resultados_agentico.json         (corrida completa)
"""

import json
import time
import glob
import os
from pathlib import Path

from embeddings import modelo, K_VECINOS
from core import orientar_baseline, MODELO_DEBUG, MODELO_FINAL
from agente import orientar_agentico
from vectorstore import obtener_coleccion, recuperar_k_chroma

# Reutilizamos utilidades de casos del motor.py de tu amiga.
from motor import (
    cargar_casos,
    texto_anamnesis,
    contexto_para_orientador,
    acierto,
    CARPETA_MANUALES,
    contar_manuales,
)

MODELO = MODELO_FINAL   # cambia a MODELO_FINAL para la corrida final
K = K_VECINOS

# --- Subconjunto de casos duros. Para los 90: SUBCONJUNTO = None ---
SUBCONJUNTO = SUBCONJUNTO = None

def correr_motor_agentico():
    print("Preparando corpus (ChromaDB)...")
    coleccion = obtener_coleccion(CARPETA_MANUALES)
    print(f"Fragmentos en la coleccion: {coleccion.count()}\n")

    casos = cargar_casos()
    if SUBCONJUNTO:
        casos = [c for c in casos if c["id"] in SUBCONJUNTO]
        salida = "resultados_agentico_subset.json"
        print(f"Modo subconjunto: corriendo {len(casos)} casos duros "
              f"(de un total de 90).\n")
    else:
        salida = "resultados_agentico.json"
        print(f"Cargados {len(casos)} casos (corrida completa).\n")

    anamnesis_textos = [texto_anamnesis(c) for c in casos]
    print("Embebiendo anamnesis...")
    anam_emb = modelo.encode(anamnesis_textos, show_progress_bar=False,
                             convert_to_numpy=True)
    print()

    resultados = []
    print(f"Corriendo {len(casos)} casos (RAG agentico + baseline cada uno)\n")

    respaldo_cuenta = {"totalmente": 0, "parcialmente": 0, "sin_respaldo": 0}
    n_revision = 0

    for idx, caso in enumerate(casos):
        anam_txt = anamnesis_textos[idx]
        print(f"[{caso['id']}] area real = {caso['area_confirmada']}")

        # Retrieval global via Chroma (pasando el embedding ya calculado)
        top_k = recuperar_k_chroma(coleccion, k=K,
                                   query_embedding=anam_emb[idx].tolist())
        contexto = contexto_para_orientador(top_k)

        # Rama RAG agentica
        t0 = time.time()
        try:
            r_rag = orientar_agentico(anam_txt, contexto, modelo=MODELO)
        except Exception as e:
            r_rag = {"area_sugerida": None, "_error": str(e), "confidence": 0.0,
                     "_agentico": {"nivel_respaldo": None}}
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

        traza = r_rag.get("_agentico", {})
        nivel = traza.get("nivel_respaldo")
        if nivel in respaldo_cuenta:
            respaldo_cuenta[nivel] += 1
        if r_rag.get("needs_human_review"):
            n_revision += 1

        print(f"   RAG      -> {r_rag.get('area_sugerida')}  {'OK' if ok_rag else 'X'}  "
              f"(conf {r_rag.get('confidence')}, respaldo {nivel}, "
              f"revision {r_rag.get('needs_human_review')}, {dt_rag:.1f}s)")
        print(f"   baseline -> {r_base.get('area_sugerida')}  {'OK' if ok_base else 'X'}  "
              f"(conf {r_base.get('confidence')}, {dt_base:.1f}s)\n")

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
                "_agentico": traza,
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
            "agentico": True,
            "validador": "fundamentacion_sin_cambio_de_area",
            "subconjunto": bool(SUBCONJUNTO),
        },
        "casos": resultados,
    }
    Path(salida).write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                            encoding="utf-8")

    n = len(resultados)
    ac_rag = sum(1 for r in resultados if r["rag"]["acierto"])
    ac_base = sum(1 for r in resultados if r["baseline"]["acierto"])
    print("=" * 60)
    print("RESUMEN AGENTICO" + (" (subconjunto)" if SUBCONJUNTO else " (completo)"))
    print("=" * 60)
    print(f"Casos:                  {n}")
    print(f"Acierto RAG agentico:   {ac_rag}/{n}  ({100*ac_rag/n:.0f}%)")
    print(f"Acierto baseline:       {ac_base}/{n}  ({100*ac_base/n:.0f}%)")
    print(f"\nCasos marcados para revision humana: {n_revision}/{n}")
    print("Respaldo de la fundamentacion:")
    for niv in ("totalmente", "parcialmente", "sin_respaldo"):
        print(f"  {niv:14s} {respaldo_cuenta[niv]}")
    print(f"\nResultados en: {salida}")
    if SUBCONJUNTO:
        print("(Modo subconjunto: para los 90 casos, pon SUBCONJUNTO = None)")


if __name__ == "__main__":
    correr_motor_agentico()
