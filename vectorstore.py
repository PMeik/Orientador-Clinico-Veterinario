"""
vectorstore.py — capa de base de datos vectorial (ChromaDB) para el corpus
de manuales veterinarios.
 
Reemplaza el cache manual que tenias en motor.py (cache_corpus_emb.npy +
cache_corpus_frags.json + cache_corpus_firma.txt) por una coleccion Chroma
persistente en disco. La logica es la misma que ya tenias, solo que ahora
Chroma guarda los vectores y hace el top-k por vos.
 
IMPORTANTE: los embeddings los seguimos generando NOSOTROS con el mismo
modelo multilingue de embeddings.py (paraphrase-multilingual-mpnet-base-v2).
No usamos la embedding function interna de Chroma para no perder el modelo
que ya elegiste y para no depender de internet en cada corrida.
"""
 
import os
import glob
import hashlib
import chromadb
 
from cargador import cargar_manual
from embeddings import modelo  # el SentenceTransformer ya cargado
 
# Carpeta donde Chroma persiste el indice (se crea sola en el primer run)
CHROMA_DIR = "chroma_db"
NOMBRE_COLECCION = "manuales_vet"
 
# Distancia coseno para que el score sea comparable al de tu similitud_coseno
METADATA_COLECCION = {"hnsw:space": "cosine"}
 
 
def _cliente_chroma() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=CHROMA_DIR)
 
 
def _firma_corpus(carpeta: str) -> str:
    """
    Huella del estado del corpus: nombre, tamano y fecha de modificacion de
    cada PDF de la carpeta, mas los parametros de troceo. Si esto cambia,
    hay que reconstruir la coleccion.
    """
    from cargador import MIN_FRAGMENTO, MAX_FRAGMENTO
 
    h = hashlib.md5()
    h.update(f"{MIN_FRAGMENTO}-{MAX_FRAGMENTO}".encode())
    pdfs = sorted(glob.glob(os.path.join(carpeta, "*.pdf")))
    if not pdfs:
        print(f"  AVISO: no encontre PDF en {carpeta}")
    for ruta in pdfs:
        st = os.stat(ruta)
        h.update(f"{ruta}-{st.st_size}-{st.st_mtime}".encode())
    return h.hexdigest()
 
 
def _coleccion_esta_al_dia(client, firma_actual: str) -> bool:
    """Compara la firma guardada en los metadatos de la coleccion contra la actual."""
    try:
        col = client.get_collection(NOMBRE_COLECCION)
    except Exception:
        return False
    firma_guardada = (col.metadata or {}).get("firma_corpus")
    return firma_guardada == firma_actual and col.count() > 0
 
 
def obtener_coleccion(carpeta_pdfs: str):
    """
    Devuelve la coleccion Chroma lista para consultar. Si el corpus no
    cambio desde la ultima corrida, reusa lo que ya esta en disco. Si
    cambio (o es la primera vez), la reconstruye desde cero.
    """
    client = _cliente_chroma()
    firma_actual = _firma_corpus(carpeta_pdfs)
 
    if _coleccion_esta_al_dia(client, firma_actual):
        col = client.get_collection(NOMBRE_COLECCION)
        print(f"Coleccion '{NOMBRE_COLECCION}' sin cambios: "
              f"{col.count()} fragmentos ya indexados en Chroma.\n")
        return col
 
    print("Corpus nuevo o modificado: reconstruyendo la coleccion en Chroma...")
    # Si ya existia con una firma vieja, la tiramos y arrancamos limpio
    try:
        client.delete_collection(NOMBRE_COLECCION)
    except Exception:
        pass
 
    metadata = dict(METADATA_COLECCION)
    metadata["firma_corpus"] = firma_actual
    col = client.create_collection(NOMBRE_COLECCION, metadata=metadata)
 
    pdfs = sorted(glob.glob(os.path.join(carpeta_pdfs, "*.pdf")))
    total = 0
    for ruta_pdf in pdfs:
        nombre_manual = os.path.splitext(os.path.basename(ruta_pdf))[0]
        fragmentos = cargar_manual(ruta_pdf, nombre_manual)
        if not fragmentos:
            continue
        print(f"  [{nombre_manual}] {len(fragmentos)} fragmentos. Embebiendo...")
 
        textos = [f["texto"] for f in fragmentos]
        embeddings = modelo.encode(textos, show_progress_bar=True,
                                    convert_to_numpy=True, batch_size=64).tolist()
 
        # Chroma necesita ids unicos globales -> combinamos manual + fragmento
        ids = [f"{nombre_manual}__{f['fragmento']}" for f in fragmentos]
        metadatas = [{"manual": f["manual"], "fragmento": f["fragmento"]} for f in fragmentos]
 
        # add() en tandas para no mandar listas gigantes de una
        TANDA = 256
        for i in range(0, len(ids), TANDA):
            col.add(
                ids=ids[i:i + TANDA],
                embeddings=embeddings[i:i + TANDA],
                documents=textos[i:i + TANDA],
                metadatas=metadatas[i:i + TANDA],
            )
        total += len(fragmentos)
 
    print(f"Coleccion lista. Total indexado: {total} fragmentos.\n")
    return col
 
 
def recuperar_k_chroma(coleccion, texto_query: str = None, k: int = 7,
                        query_embedding=None) -> list[dict]:
    """
    Equivalente a recuperar_k() de embeddings.py, pero consultando Chroma
    en vez de la matriz numpy en memoria.
 
    Se le puede pasar:
    - texto_query: un string, y esta funcion lo embebe (encode de a uno).
    - query_embedding: un vector ya calculado (ej. si embebiste todas las
      anamnesis juntas en batch antes, como hacia motor.py originalmente).
      Preferi esta opcion cuando proceses muchos casos, es mas eficiente.
 
    Devuelve una lista de dicts: {"manual", "fragmento", "texto", "score"},
    donde score = 1 - distancia_coseno (mas alto = mas parecido, igual que antes).
    """
    if query_embedding is None:
        if texto_query is None:
            raise ValueError("Pasa texto_query o query_embedding")
        query_embedding = modelo.encode([texto_query], convert_to_numpy=True).tolist()[0]
 
    res = coleccion.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
 
    resultados = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        resultados.append({
            "manual": meta["manual"],
            "fragmento": meta["fragmento"],
            "texto": doc,
            "score": float(1 - dist),  # cosine distance -> similitud
        })
    return resultados