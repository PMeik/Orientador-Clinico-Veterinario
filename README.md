# Orientador Clínico Veterinario — RAG para orientación de área de afección

Sistema de **soporte clínico no autoritativo** que, a partir de una anamnesis
veterinaria, sugiere el **área de afección** clínica más probable a considerar,
de forma fundamentada y trazable a una fuente documental. No diagnostica ni
reemplaza al veterinario: orienta hacia dónde mirar.

El proyecto está construido sobre una arquitectura de **Generación Aumentada por
Recuperación (RAG)** y compara, de forma controlada, el desempeño del modelo
**con recuperación** (RAG) contra una **línea base sin recuperación** (baseline),
para medir si apoyarse en un corpus de manuales clínicos aporta valor real sobre
el conocimiento interno del modelo.

> Trabajo de investigación aplicada en RAG/LLM para dominios especializados.
> Las salidas del sistema son orientativas y están sujetas a validación por un
> profesional veterinario.

---

## Qué hace

Por cada caso clínico, el sistema:

1. Recupera, desde un único pozo con todos los manuales, los fragmentos de
   conocimiento más cercanos a la anamnesis (recuperación semántica por
   similitud de significado, no por palabras clave).
2. **Rama RAG:** entrega al modelo la anamnesis + los fragmentos recuperados y
   le pide sugerir el área fundamentándose en esa evidencia.
3. **Rama baseline:** entrega solo la anamnesis, sin fragmentos. Responde desde
   el conocimiento interno del modelo. Es el control del experimento.
4. Compara cada sugerencia contra el área confirmada (ground truth validado por
   experto, que el sistema nunca ve) y registra el acierto de cada rama.

Cada respuesta del orientador incluye:

- **Área sugerida**, elegida de una lista cerrada de áreas válidas.
- **Áreas secundarias** a considerar (para mitigar el sesgo de fijación en una
  sola hipótesis).
- **Fundamento** que conecta los signos con el conocimiento recuperado.
- **Evidence snippet**: extracto literal del corpus como ancla anti-alucinación.
- **Fuente** (manual y fragmento) para trazabilidad.
- **Confianza** y marca de **necesidad de revisión humana** bajo umbral.
- **Exámenes sugeridos**: estudios complementarios que el caso justifica, solo
  cuando un fragmento del corpus los respalda (capa de apoyo, fuera de la
  métrica principal, validada cualitativamente por experto).

---

## Estructura del repositorio

```
veterinaria/
├── cargador.py            # PDF -> texto limpio -> fragmentos
├── embeddings.py          # vectorización y recuperación semántica (top-k)
├── core.py                # orientador: prompt, llamada al LLM, salida estructurada
├── motor.py               # pipeline: prepara corpus, recorre casos, RAG + baseline
├── sonda_vet.py           # análisis: matriz RAG vs baseline (patrones de acierto)
├── verificar_evidencia.py # análisis: trazabilidad de las citas (prueba del Ctrl+F)
├── data/
│   ├── casos.json         # 90 casos clínicos con ground truth y metadatos de diseño
│   └── manuales/          # corpus de manuales veterinarios en PDF (no versionado)
├── resultados.json        # salida de la última corrida
├── requirements.txt
└── README.md
```

---

## Diseño del conjunto de casos

`data/casos.json` contiene **90 casos clínicos** estructurados (motivo de
consulta, historia, signos) con un `area_confirmada` que actúa como ground
truth validado por una veterinaria experta y que el sistema no ve.

El conjunto cruza dos ejes independientes:

- **Cobertura del corpus.** 60 casos **dentro de cobertura** (áreas con manual
  clínico dedicado: digestivo, dermatológico, neurológico, endocrino,
  odontológico) y 30 casos **fuera de cobertura** (áreas que el sistema puede
  sugerir pero sin manual dedicado: cardiovascular, respiratorio, urinario,
  musculoesquelético).
- **Dificultad y calidad de anamnesis.** Casos fáciles, medios y difíciles, con
  anamnesis buena, mediana o pobre, asignados de forma independiente de la
  cobertura.

Cruzar ambos ejes permite distinguir, ante un fallo, si se debe a la dificultad
clínica del caso o a la falta de cobertura del corpus. Los campos que empiezan
con guion bajo (`_nivel`, `_cobertura_corpus`, `_calidad_anamnesis`, `_trampa`)
son metadatos de diseño que el sistema ignora.

---

## Instalación

Requiere **Python 3.10+**.

```bash
# 1. Clonar
git clone https://github.com/<tu-usuario>/<tu-repo>.git
cd <tu-repo>

# 2. (Recomendado) entorno virtual
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Dependencias
pip install -r requirements.txt
```

### Configurar la API key

El sistema usa la API de Anthropic. Creá un archivo `.env` en la raíz con:

```
ANTHROPIC_API_KEY=tu_clave_aqui
```

> El archivo `.env` está excluido por `.gitignore` y **nunca** debe subirse al
> repositorio.

### Corpus de manuales

Los PDFs de manuales no se versionan (son pesados y con derechos). Colocá tus
manuales en la carpeta configurada como corpus. El sistema los descubre
automáticamente: basta con depositar un PDF para que entre al corpus, y la
etiqueta de trazabilidad se deriva del nombre del archivo.

La primera ejecución trocea y vectoriza todo el corpus (proceso lento) y guarda
un **caché en disco**. Las ejecuciones siguientes, si los manuales no cambiaron,
cargan el caché en segundos.

---

## Uso

```bash
# Verificar que la API conecta (caso de prueba)
python core.py

# Inspeccionar el troceado de los PDF
python cargador.py

# Correr el experimento completo (RAG + baseline sobre los 90 casos)
python motor.py
```

`motor.py` genera `resultados.json`. Sobre ese archivo corren los análisis, que
**no** vuelven a llamar al modelo:

```bash
# Matriz comparativa RAG vs baseline (ambos aciertan / RAG rescata /
# RAG confunde / ambos fallan)
python sonda_vet.py

# Trazabilidad de las citas: % de evidence snippets verificables en su fuente
python verificar_evidencia.py
python verificar_evidencia.py --umbral 0.90
python verificar_evidencia.py --csv detalle.csv
```

---

## Reproducibilidad

- El modelo se ejecuta con `temperature=0.0` para maximizar la consistencia
  entre corridas. La API no garantiza determinismo absoluto, por lo que
  `temperature=0` es el control disponible, no una garantía total.
- El caché de embeddings persiste los vectores exactos, de modo que dos corridas
  sobre el mismo corpus usan idénticos vectores de recuperación, eliminando esa
  fuente de variabilidad.
- El modelo de embeddings es multilingüe
  (`paraphrase-multilingual-mpnet-base-v2`), adecuado para corpus y casos que
  mezclan español e inglés, y corre en CPU.

---

## Estado y limitaciones

- Sistema de **soporte orientativo**, no de diagnóstico. Toda salida requiere
  juicio profesional veterinario.
- El ground truth de los casos es validado por experto; algunos casos de
  anamnesis pobre tienen ground truth tentativo por diseño.
- La capa de exámenes sugeridos se evalúa de forma cualitativa por experto y no
  forma parte de la métrica cuantitativa de acierto de área.
- La fidelidad de las citas (verificabilidad del evidence snippet) depende del
  modelo usado; modelos más pequeños tienden a parafrasear en lugar de copiar
  literal, lo que reduce la trazabilidad.

---

## Licencia

Ver el archivo [LICENSE](LICENSE).
