"""
embeddings.py — el retrieval del sistema.

Para cada requisito de la rúbrica clínica, encuentra los k fragmentos más
parecidos de cada manual veterinario. Esos fragmentos (pocos, relevantes) se
le pasan al juez LLM de core.py para que evalúe el abordaje diagnóstico.

Modelo: paraphrase-multilingual-mpnet-base-v2
- Multilingüe (sirve si los manuales o los casos mezclan español e inglés)
- ~470 MB, corre en CPU sin GPU
- La primera corrida descarga el modelo desde HuggingFace, después queda cacheado
"""

import os
import glob
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from cargador import cargar_manual


MODELO_EMB = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
K_VECINOS = 7  # cuántos fragmentos se le pasan al juez por requisito.
               # Empezamos en 7 como en el proyecto base; se puede recalibrar
               # mirando si el fragmento correcto del manual queda dentro del top.


# ---------------------------------------------------------------------------
# Carga el modelo una sola vez (es global del módulo).
# Si lo importás desde otro archivo, esto se ejecuta una vez al importar.
# ---------------------------------------------------------------------------
print(f"Cargando modelo de embeddings ({MODELO_EMB})...")
modelo = SentenceTransformer(MODELO_EMB)
print("Modelo cargado.\n")


def cargar_rubrica(ruta: str = "data/rubrica.json") -> list[dict]:
    """Devuelve la lista de requisitos clínicos del JSON."""
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)["requisitos"]


def similitud_coseno(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Similitud de coseno entre un vector a y una matriz de vectores b.
    Devuelve un array con un score por cada fila de b.

    En simple: 1.0 = idénticos en significado, 0.0 = no se parecen.
    Para texto del mismo dominio, valores >0.4 ya son bastante relevantes.
    Si ves todo por debajo de 0.3, probablemente el troceo del manual está mal.
    """
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return b_norm @ a_norm


def recuperar_k(requisito_emb: np.ndarray,
                fragmentos: list[dict],
                fragmentos_emb: np.ndarray,
                k: int = K_VECINOS) -> list[dict]:
    """
    Devuelve los k fragmentos más parecidos al requisito.
    Cada fragmento devuelto incluye su score de similitud.
    """
    scores = similitud_coseno(requisito_emb, fragmentos_emb)
    # Índices de los k más altos, ordenados de mayor a menor
    top_idx = np.argsort(scores)[::-1][:k]
    resultados = []
    for i in top_idx:
        frag_con_score = dict(fragmentos[i])  # copia
        frag_con_score["score"] = float(scores[i])
        resultados.append(frag_con_score)
    return resultados


def preparar_manual(ruta_pdf: str, nombre_manual: str) -> tuple[list[dict], np.ndarray]:
    """
    Pipeline: PDF → fragmentos → matriz de embeddings.
    Devuelve los fragmentos y sus embeddings alineados por índice.
    """
    print(f"Cargando {nombre_manual}...")
    fragmentos = cargar_manual(ruta_pdf, nombre_manual)
    print(f"  {len(fragmentos)} fragmentos. Embebiendo...")
    textos = [c["texto"] for c in fragmentos]
    embeddings = modelo.encode(textos, show_progress_bar=True, convert_to_numpy=True)
    print(f"  Listo. Matriz: {embeddings.shape}\n")
    return fragmentos, embeddings


def cargar_manuales_desde_carpeta(carpeta: str) -> dict:
    """
    Lee todos los PDFs de una carpeta y los prepara como manuales.
    La clave del diccionario es el nombre del archivo sin extensión
    (espacios reemplazados por guiones bajos).
    """
    manuales = {}
    pdfs = glob.glob(os.path.join(carpeta, "*.pdf"))

    if not pdfs:
        print(f"⚠️  No se encontraron PDFs en: {carpeta}")
        return manuales

    print(f"Se encontraron {len(pdfs)} PDFs en la carpeta.\n")
    for ruta_pdf in pdfs:
        nombre = os.path.splitext(os.path.basename(ruta_pdf))[0]
        clave = nombre.replace(" ", "_")
        manuales[clave] = preparar_manual(ruta_pdf, nombre)

    return manuales


# ---------------------------------------------------------------------------
# TEST — corré "python embeddings.py" para ver el retrieval funcionando.
# Te muestra, por cada requisito clínico, los k fragmentos más parecidos de
# cada manual. Es tu chequeo manual: ¿el embedding trae lo relevante?
# Si los scores son muy bajos (<0.3) o trae portadas/créditos, el troceo
# del manual en cargador.py necesita ajuste.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 1. Cargar y embeber todos los PDFs de la carpeta
    CARPETA_MANUALES = r"D:\proyectos\pdfs\documentos"
    manuales = cargar_manuales_desde_carpeta(CARPETA_MANUALES)

    # 2. Cargar y embeber los requisitos clínicos de la rúbrica
    requisitos = cargar_rubrica()
    print(f"Embebiendo {len(requisitos)} requisitos de la rúbrica...")
    textos_reqs = [r["requisito"] for r in requisitos]
    reqs_emb = modelo.encode(textos_reqs, show_progress_bar=True, convert_to_numpy=True)
    print()

    # 3. Para los primeros requisitos, mostrar qué fragmentos recuperó.
    #    Cambiá el slice [:3] por [:14] para ver todos.
    print("=" * 70)
    print("PREVIEW DEL RETRIEVAL")
    print("=" * 70)
    for i, req in enumerate(requisitos[:3]):
        print(f"\n[{req['id']}] {req['requisito'][:90]}...")
        print(f"        Dimensión: {req.get('dimension', '-')}")
        for nombre_manual, (fragmentos, frag_emb) in manuales.items():
            print(f"\n  → {nombre_manual}:")
            top = recuperar_k(reqs_emb[i], fragmentos, frag_emb, k=3)
            for c in top:
                preview = c["texto"][:80].replace("\n", " ")
                print(f"    [{c['score']:.3f}] frag {c['fragmento']}: {preview}...")