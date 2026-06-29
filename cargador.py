"""
cargador.py — convierte un PDF de manual veterinario en una lista de
fragmentos de texto.

Cada fragmento es un dict: {"fragmento": "0", "texto": "En casos de...", "manual": "MedicinaInterna"}
El numero de fragmento permite despues citar de donde salio la evidencia.

DIFERENCIA CLAVE con el proyecto de leyes:
Las leyes se cortan por "Articulo N". Los manuales NO tienen esa estructura,
tienen capitulos, secciones y parrafos. Por eso aca troceamos por bloques de
texto (parrafos), agrupando hasta un tamano objetivo para que cada fragmento
sea una unidad de sentido y no una linea suelta ni un capitulo entero.
"""

import re
import pdfplumber
from pathlib import Path

# Tamano objetivo de cada fragmento, en caracteres.
# Muy chico -> fragmentos sin contexto. Muy grande -> el embedding se diluye
# y el retrieval pierde precision (es lo que traia portadas en el test).
MIN_FRAGMENTO = 200    # descarta bloques mas cortos que esto (ruido, titulos sueltos)
MAX_FRAGMENTO = 1200   # si un bloque pasa esto, se parte


def pdf_a_texto(ruta_pdf: str) -> str:
    """Extrae todo el texto del PDF como un solo string."""
    paginas = []
    with pdfplumber.open(ruta_pdf) as pdf:
        for p in pdf.pages:
            t = p.extract_text()
            if t:
                paginas.append(t)
    return "\n".join(paginas)


def limpiar(texto: str) -> str:
    """
    Limpieza para manuales. Quita ruido tipico de PDFs de libros que ensucia
    el retrieval: palabras cortadas por guion, numeros de pagina, front matter
    editorial, datos de contacto, espacios repetidos.
    """
    # 1. arreglar palabras cortadas por salto de linea del PDF
    texto = re.sub(r"-\n", "", texto)

    # 2. eliminar numeros de pagina sueltos
    texto = re.sub(r"\n\s*\d{1,4}\s*\n", "\n\n", texto)

    # 3. headers/pies de pagina
    texto = re.sub(r"(?i)(page\s*\d+|pagina\s*\d+)", "", texto)

    # 4. ruido de tabla de contenidos
    texto = re.sub(r"(?i)table of contents", "", texto)
    texto = re.sub(r"(?i)\bcontents\b", "", texto)

    # --- front matter (bloques editoriales) ---
    # IMPORTANTE: estas reglas actuan LINEA POR LINEA (^...$ con flag m), nunca
    # con .*? multilinea, para no comerse parrafos clinicos que vengan pegados
    # despues de una palabra editorial como "Elsevier" o "copyright".
    texto = re.sub(r"(?im)^.*\bisbn\b.*$", "", texto)                 # linea de ISBN
    texto = re.sub(r"(?im)^.*\b(all rights reserved|copyright)\b.*$", "", texto)
    texto = re.sub(r"(?im)^.*white word publications.*$", "", texto)
    texto = re.sub(r"(?im)^(dr\.|dra\.|mtro\.|lic\.).*$", "", texto)  # lineas de autoria

    # --- datos de contacto (todas seguras: borran inline o por linea) ---
    texto = re.sub(r"(?i)[\w\.-]+@[\w\.-]+\.\w+", "", texto)          # emails
    texto = re.sub(r"(?i)\bwww\.[^\s]+\b", "", texto)                 # webs
    texto = re.sub(r"\+\d[\d \t\-\(\)]{6,}", "", texto)             # telefonos (solo espacio horizontal)
    texto = re.sub(r"(?im)^.*(e-?mail|fax|tel|telephone|phone|website|web site|address).*$",
                   "", texto)                                          # labels de contacto

    # --- limpieza final ---
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto


def _partir_largo(bloque: str, maximo: int) -> list[str]:
    """Si un bloque es mas largo que `maximo`, lo parte por oraciones."""
    if len(bloque) <= maximo:
        return [bloque]
    oraciones = re.split(r"(?<=[.!?])\s+", bloque)
    partes, actual = [], ""
    for o in oraciones:
        if len(actual) + len(o) + 1 > maximo and actual:
            partes.append(actual.strip())
            actual = o
        else:
            actual = f"{actual} {o}".strip()
    if actual.strip():
        partes.append(actual.strip())
    return partes


def trocear(texto: str, manual: str) -> list[dict]:
    """
    Corta el texto del manual en fragmentos numerados. Separa por parrafos
    (saltos dobles), descarta los muy cortos, parte los muy largos.
    """
    bloques_crudos = re.split(r"\n\s*\n", texto)
    fragmentos = []
    n = 0
    for bloque in bloques_crudos:
        bloque = bloque.strip()
        if len(bloque) < MIN_FRAGMENTO:
            continue
        for parte in _partir_largo(bloque, MAX_FRAGMENTO):
            if len(parte) < MIN_FRAGMENTO:
                continue
            fragmentos.append({
                "manual": manual,
                "fragmento": str(n),
                "texto": parte,
            })
            n += 1
    return fragmentos


def cargar_manual(ruta_pdf: str, nombre_manual: str) -> list[dict]:
    """Pipeline completo: PDF -> texto -> limpio -> fragmentos."""
    texto = pdf_a_texto(ruta_pdf)
    texto = limpiar(texto)
    return trocear(texto, nombre_manual)

if __name__ == "__main__":
    carpeta = Path(r"D:\proyectos\pdfs\documentos")

    pruebas = []

    # crea lista automática de PDFs
    for pdf in carpeta.glob("*.pdf"):
        nombre = pdf.stem  # nombre del archivo sin .pdf

        pruebas.append((str(pdf), nombre))

    for ruta, nombre in pruebas:
        print(f"\n{'='*60}\n{nombre}  ({ruta})\n{'='*60}")
        try:
            fragmentos = cargar_manual(ruta, nombre)
            print(f"Fragmentos detectados: {len(fragmentos)}\n")

            medio = len(fragmentos) // 2
            for c in fragmentos[medio:medio + 3]:
                preview = c["texto"][:120].replace("\n", " ")
                print(f"  frag {c['fragmento']}: {preview}...")

        except FileNotFoundError:
            print(f"  No encontre el archivo en {ruta}")