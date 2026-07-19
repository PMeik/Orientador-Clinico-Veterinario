# Orientador Clínico Veterinario — RAG para orientación de área de afección

Sistema de **soporte clínico no autoritativo** que, a partir de una anamnesis
veterinaria, sugiere el **área de afección** clínica más probable a considerar,
de forma fundamentada y trazable a una fuente documental. No diagnostica ni
reemplaza al veterinario: orienta hacia dónde mirar y, cuando no puede
fundamentar su sugerencia en la literatura disponible, lo señala explícitamente.

El proyecto está construido sobre una arquitectura de **Generación Aumentada por
Recuperación (RAG)** con base vectorial **ChromaDB**, e implementa dos
configuraciones comparables: una **versión simple** y una **versión agéntica**
que incorpora un validador de fundamentación sobre la respuesta generada. Ambas
se contrastan contra una **línea base sin recuperación** para medir el aporte
real del corpus frente al conocimiento interno del modelo.

> Trabajo de investigación aplicada en RAG/LLM para dominios especializados.
> Las salidas del sistema son orientativas y están sujetas a validación por un
> profesional veterinario.

---

## Qué hace

Por cada caso clínico, el sistema:

1. Recupera desde ChromaDB los fragmentos de conocimiento más cercanos a la
   anamnesis (recuperación semántica por similitud de significado, no por
   palabras clave), sobre un único pozo con todos los manuales.
2. **Rama RAG:** entrega al modelo la anamnesis junto a los fragmentos
   recuperados y le pide sugerir el área fundamentándose en esa evidencia.
3. **Rama baseline:** entrega solo la anamnesis, sin fragmentos. Responde desde
   el conocimiento interno del modelo. Es el control del experimento.
4. **Capa agéntica (opcional):** un segundo agente evalúa si la cita y el
   fundamento están respaldados por los fragmentos, ajusta la confianza y marca
   el caso para revisión humana cuando el respaldo es débil o nulo.
5. Compara cada sugerencia contra el área confirmada (ground truth validado por
   experta, que el sistema nunca ve) y registra el acierto de cada rama.

Cada respuesta del orientador incluye:

- **Área sugerida**, elegida de una lista cerrada de áreas válidas.
- **Áreas secundarias** a considerar (para mitigar el sesgo de fijación en una
  sola hipótesis).
- **Fundamento** que conecta los signos con el conocimiento recuperado.
- **Evidence snippet**: extracto literal del corpus como ancla anti-alucinación.
- **Fuente** (manual y fragmento) para trazabilidad.
- **Confianza** y marca de **necesidad de revisión humana** bajo umbral.
- **Exámenes sugeridos**: estudios complementarios que el caso justifica, solo
  cuando un fragmento del corpus los respalda.

En la versión agéntica se añade además el **nivel de respaldo** de la
fundamentación, en una escala de tres niveles (totalmente, parcialmente, sin
respaldo).

---

## Estructura del repositorio

```
veterinaria/
├── cargador.py             # PDF -> texto limpio -> fragmentos
├── embeddings.py           # modelo de embeddings multilingüe
├── vectorstore.py          # capa ChromaDB: indexación y recuperación top-k
├── core.py                 # orientador: prompt, llamada al LLM, salida estructurada
├── agente.py               # validador de fundamentación (capa agéntica)
├── motor.py                # pipeline simple: RAG + baseline sobre los casos
├── motor_agentico.py       # pipeline agéntico: RAG + validador + baseline
├── sonda_vet.py            # análisis: matriz RAG vs baseline (patrones de acierto)
├── verificar_evidencia.py  # análisis: trazabilidad de las citas (prueba del Ctrl+F)
├── data/
│   ├── casos.json          # 90 casos clínicos con ground truth y metadatos
│   └── manuales/           # corpus de manuales en PDF (no versionado)
├── chroma_db/              # índice vectorial persistente (no versionado)
├── resultados.json         # salida del pipeline simple
├── resultados_agentico.json # salida del pipeline agéntico
├── requirements.txt
└── README.md
```

---

## Arquitectura

El sistema se organiza en capas con responsabilidades separadas, de modo que
cada una puede evolucionar sin afectar a las demás:

**Capa de ingesta** (`cargador.py`): extrae el texto de los PDF con pdfplumber,
elimina el ruido editorial (números de página, encabezados, ISBN, datos de
contacto) y trocea por párrafos, descartando bloques menores a 200 caracteres y
subdividiendo los mayores a 1.200.

**Capa de recuperación** (`embeddings.py` + `vectorstore.py`): vectoriza los
fragmentos con un modelo multilingüe y los indexa en ChromaDB con persistencia
en disco. La colección se reconstruye solo cuando cambian los manuales de
origen, detectado mediante una firma del corpus.

**Capa de generación** (`core.py`): construye el prompt con la anamnesis y los
fragmentos recuperados, y produce una salida estructurada con el área sugerida,
su fundamento y la cita de respaldo.

**Capa agéntica** (`agente.py`): evalúa la fundamentación de la respuesta
generada contra los fragmentos recuperados, sin modificar el área sugerida. Su
función es señalar cuándo una orientación no está respaldada por la literatura,
no corregirla.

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
clínica del caso o a la falta de cobertura del corpus. Varios casos incorporan
trampas deliberadas, donde el motivo de consulta apunta hacia un área distinta
de la correcta. Los campos que empiezan con guion bajo (`_nivel`,
`_cobertura_corpus`, `_calidad_anamnesis`, `_trampa`) son metadatos de diseño
que el sistema ignora.

---

## Instalación

Requiere **Python 3.10+**.

```bash
# 1. Clonar
git clone https://github.com/PMeik/Orientador-Clinico-Veterinario.git
cd Orientador-Clinico-Veterinario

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

Los PDF de manuales no se versionan, ya que son pesados y están sujetos a
derechos de autor. Colocá tus manuales en la carpeta configurada como corpus y
ajustá la constante `CARPETA_MANUALES` en `motor.py` con la ruta local. El
sistema descubre los PDF automáticamente y deriva la etiqueta de trazabilidad
del nombre del archivo.

La primera ejecución trocea, vectoriza e indexa todo el corpus en ChromaDB, un
proceso que puede tardar varios minutos. Las ejecuciones siguientes reutilizan
el índice persistido y arrancan en segundos, salvo que cambien los manuales.

---

## Uso

```bash
# Verificar que la API conecta (caso de prueba)
python core.py

# Probar el validador de fundamentación de forma aislada
python agente.py

# Pipeline simple: RAG + baseline sobre los 90 casos
python motor.py

# Pipeline agéntico: RAG + validador + baseline
python motor_agentico.py
```

`motor.py` genera `resultados.json` y `motor_agentico.py` genera
`resultados_agentico.json`. Sobre esos archivos corren los análisis, que **no**
vuelven a llamar al modelo:

```bash
# Matriz comparativa RAG vs baseline
python sonda_vet.py

# Trazabilidad de las citas
python verificar_evidencia.py
python verificar_evidencia.py --umbral 0.90
python verificar_evidencia.py --csv detalle.csv
```

`motor_agentico.py` admite un **modo subconjunto** que ejecuta solo los casos de
mayor dificultad, útil para iterar sin consumir la cuota completa de API. Se
controla mediante la constante `SUBCONJUNTO` al inicio del archivo.

---

## Resultados

Evaluación sobre los 90 casos con Claude Sonnet 4.6, corpus de 49 manuales y
63.763 fragmentos indexados:

| Métrica | Baseline | RAG | RAG agéntico |
|---|---|---|---|
| Acierto de área | 86/90 (95,6%) | 86/90 (95,6%) | 86/90 (95,6%) |
| Trazabilidad de citas | — | 43,0% | 44,8% |
| Casos marcados para revisión | — | — | 43/90 |

El acierto resulta equivalente en las tres configuraciones, lo que indica que un
modelo de esta capacidad resuelve la orientación del área en buena medida con su
conocimiento interno. El aporte diferencial del sistema no reside en acertar más
casos, sino en **mostrar de dónde proviene cada sugerencia** y en **advertir
cuándo esa sugerencia no está respaldada por la literatura**, capacidades que un
modelo sin recuperación no ofrece.

La trazabilidad mejora de forma notable al usar un modelo de mayor capacidad
(25,9% con un modelo económico frente a 43,0% con uno mayor). El análisis de las
citas no verificadas muestra que el sistema generalmente no inventa información,
sino que la resume o combina desde varias partes del texto recuperado en lugar
de copiarla de forma literal.

---

## Reproducibilidad

- El modelo se ejecuta con `temperature=0.0` para maximizar la consistencia
  entre corridas. La API no expone un parámetro de semilla ni garantiza
  determinismo absoluto, por lo que esta configuración constituye el control
  disponible antes que una garantía completa.
- ChromaDB persiste los vectores exactos, de modo que dos corridas sobre el
  mismo corpus usan idénticos vectores de recuperación, eliminando esa fuente
  de variabilidad.
- El modelo de embeddings es multilingüe
  (`paraphrase-multilingual-mpnet-base-v2`), adecuado para corpus y casos que
  mezclan español e inglés, y corre en CPU sin requerir GPU.
- Se recuperan 7 fragmentos por consulta (k=7), valor fijado durante el diseño
  y ajustable en `embeddings.py`.

---

## Estado y limitaciones

- Sistema de **soporte orientativo**, no de diagnóstico. Toda salida requiere
  juicio profesional veterinario.
- El ground truth de los casos es validado por experta; algunos casos de
  anamnesis pobre tienen ground truth tentativo por diseño.
- La cobertura del corpus es desigual entre áreas clínicas, lo que afecta la
  capacidad de fundamentar orientaciones en las áreas menos representadas.
- Los manuales se etiquetan por su título, de modo que un documento puede
  aportar fragmentos sobre temas que menciona de forma tangencial. Este
  fenómeno explica parte de las confusiones observadas entre áreas vecinas.
- La fidelidad literal de las citas depende del modelo usado. Los modelos más
  pequeños tienden a parafrasear en lugar de copiar, lo que reduce la
  trazabilidad medida.
- La capa de exámenes sugeridos se evalúa de forma cualitativa por experta y no
  forma parte de la métrica cuantitativa de acierto de área.

---

## Trabajo futuro

- Etiquetado a nivel de fragmento en lugar de a nivel de manual, para reducir
  el ruido de dominios vecinos en la recuperación.
- Instrucciones más estrictas de citación literal, orientadas a elevar la
  trazabilidad verificable.
- Reintento guiado por área, aprovechando los metadatos de ChromaDB para
  recuperar evidencia dirigida cuando el respaldo inicial resulta insuficiente.
- Evaluación de la completitud de la anamnesis, que permita sugerir preguntas o
  datos faltantes antes de cerrar el caso.

---

## Licencia

Ver el archivo [LICENSE](LICENSE).