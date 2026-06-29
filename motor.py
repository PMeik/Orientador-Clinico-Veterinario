"""
motor.py — pipeline del RAG de orientacion veterinaria.

Por cada caso clinico:
  1. Recupera los k fragmentos mas parecidos a la anamnesis desde TODO el
     corpus (todos los manuales juntos en un solo pozo, no un manual fijado).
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
from pathlib import Path
import os
import hashlib
import numpy as np

from cargador import cargar_manual
from embeddings import modelo, recuperar_k, K_VECINOS
from core import orientar, orientar_baseline, MODELO_DEBUG, MODELO_FINAL



# Carpeta local donde estan los PDF del corpus. Soltar un PDF nuevo aca
# y volver a correr basta: se descubre y etiqueta solo.
CARPETA_MANUALES = Path(r"D:\proyectos\pdfs\documentos")


def descubrir_corpus(carpeta: Path) -> list[tuple[str, str]]:
    """
    Escanea la carpeta y arma (ruta, etiqueta) por cada PDF.
    La etiqueta es el nombre del archivo sin extension, solo para
    trazabilidad de la cita; NO restringe el retrieval.
    """
    pdfs = sorted(carpeta.glob("*.pdf"))
    if not pdfs:
        print(f"  AVISO: no encontre PDF en {carpeta}")
    return [(str(p), p.stem) for p in pdfs]


CORPUS = descubrir_corpus(CARPETA_MANUALES)

CASOS_PATH = "data/casos.json"
SALIDA = "resultados.json"

MODELO = MODELO_DEBUG   # cambia a MODELO_FINAL para la corrida final
K = K_VECINOS

CACHE_EMB = "cache_corpus_emb.npy"
CACHE_FRAGS = "cache_corpus_frags.json"
CACHE_FIRMA = "cache_corpus_firma.txt"

def _firma_corpus() -> str:
    """
    Huella del estado del corpus: nombre, etiqueta, tamano y fecha de
    modificacion de cada PDF. Si agregas, quitas o editas un manual, cambia.
    Tambien incluye MIN/MAX_FRAGMENTO y K para invalidar si recalibras el troceo.
    """
    h = hashlib.md5()
    from cargador import MIN_FRAGMENTO, MAX_FRAGMENTO
    h.update(f"{MIN_FRAGMENTO}-{MAX_FRAGMENTO}".encode())
    for ruta, etiqueta in CORPUS:
        h.update(etiqueta.encode())
        if os.path.exists(ruta):
            st = os.stat(ruta)
            h.update(f"{ruta}-{st.st_size}-{st.st_mtime}".encode())
        else:
            h.update(f"{ruta}-FALTA".encode())
    return h.hexdigest()

def preparar_corpus() -> tuple[list[dict], np.ndarray]:
    """
    Carga y embebe TODOS los manuales en un unico pozo de fragmentos.
    Usa cache en disco: si los PDF no cambiaron desde la ultima corrida,
    carga fragmentos + embeddings ya calculados en vez de re-embeber.
    """
    firma_actual = _firma_corpus()

    if (os.path.exists(CACHE_EMB)
            and os.path.exists(CACHE_FRAGS)
            and os.path.exists(CACHE_FIRMA)):
        with open(CACHE_FIRMA) as f:
            firma_guardada = f.read().strip()
        if firma_guardada == firma_actual:
            print("Corpus sin cambios: cargando cache desde disco...")
            emb = np.load(CACHE_EMB)
            with open(CACHE_FRAGS, encoding="utf-8") as f:
                todos = json.load(f)
            print(f"Cargados {len(todos)} fragmentos desde cache. Matriz: {emb.shape}\n")
            return todos, emb

    # Cache invalido o inexistente: reconstruir (lento, una vez)
    print("Corpus nuevo o modificado: reconstruyendo embeddings...")
    todos = []
    for ruta, etiqueta in CORPUS:
        try:
            frags = cargar_manual(ruta, etiqueta)
        except FileNotFoundError:
            print(f"  AVISO: no encontre {ruta}, lo salto.")
            continue
        todos.extend(frags)
        print(f"  [{etiqueta}] {len(frags)} fragmentos")

    print(f"\nCorpus total: {len(todos)} fragmentos. Embebiendo...")
    textos = [f["texto"] for f in todos]
    emb = modelo.encode(textos, show_progress_bar=True,
                        convert_to_numpy=True, batch_size=64)
    print(f"Listo. Matriz: {emb.shape}\n")

    # Persistir para la proxima corrida
    np.save(CACHE_EMB, emb)
    with open(CACHE_FRAGS, "w", encoding="utf-8") as f:
        json.dump(todos, f, ensure_ascii=False)
    with open(CACHE_FIRMA, "w") as f:
        f.write(firma_actual)
    print("Cache guardado.\n")

    return todos, emb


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
    print("Preparando corpus...")
    fragmentos, frag_emb = preparar_corpus()

    casos = cargar_casos()
    print(f"Cargados {len(casos)} casos.\n")

    # Embeber las anamnesis de una vez
    anamnesis_textos = [texto_anamnesis(c) for c in casos]
    print("Embebiendo anamnesis...")
    anam_emb = modelo.encode(anamnesis_textos, show_progress_bar=False, convert_to_numpy=True)
    print()

    resultados = []
    print(f"Corriendo {len(casos)} casos (RAG + baseline cada uno)\n")

    for idx, caso in enumerate(casos):
        anam_txt = anamnesis_textos[idx]
        print(f"[{caso['id']}] area real = {caso['area_confirmada']}")

        # Retrieval global contra todo el corpus
        top_k = recuperar_k(anam_emb[idx], fragmentos, frag_emb, k=K)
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
            "n_manuales": len(CORPUS),
            "n_fragmentos": len(fragmentos),
            "n_casos": len(casos),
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