# Guía Técnica y Explicación Paso a Paso del Código

Documento de apoyo para exposición en GitHub basado en [ministcode.ipynb](ministcode.ipynb) y [app_streamlit.py](app_streamlit.py). Incluye la ficha de arquitectura de cada modelo (capas y parámetros exactos de los archivos `.keras` entrenados) junto con los fragmentos clave de código.

---

## Tabla de Contenidos

1. [Sección 1: Clasificación MNIST con Red Densa (DNN)](#1-sección-1-clasificación-mnist-con-red-densa-dnn)
2. [Sección 2: Clasificación MNIST con Red Convolucional (CNN 2D)](#2-sección-2-clasificación-mnist-con-red-convolucional-cnn-2d)
3. [Sección 3: Regresión No Lineal (Función Coseno)](#3-sección-3-regresión-no-lineal-función-coseno)
4. [Sección 4: Series de Tiempo Complejas (Comparativa de 5 Modelos)](#4-sección-4-series-de-tiempo-complejas-comparativa-de-5-modelos)
5. [Sección 5: Agente RAG Dual (Online Gemini + Local Ollama)](#5-sección-5-agente-rag-dual-online-gemini--local-ollama)

---

## 1. Sección 1: Clasificación MNIST con Red Densa (DNN)

**Ficha técnica (`mnist_model.keras`):**
- **Entrada:** `1` capa (`784` valores — imagen `28×28` aplanada y normalizada a `[0, 1]`).
- **Capas ocultas:** `2` capas `Dense(64, relu)` *(en el cuaderno se define `[128, 64]` para entrenamiento desde cero)*.
- **Salida:** `1` capa `Dense(10, softmax)` (probabilidad para los dígitos `0–9`).
- **Parámetros totales:** **55,050** (`mnist_model.keras`).
- **Entrenamiento:** Optimizador `adam`, pérdida `sparse_categorical_crossentropy`, `15` épocas, `batch_size=64`.

```python
# Normalización [0, 1] y aplanado a vector de 784 características
x_train_dense = (x_train_mnist / 255.0).reshape(-1, 784).astype('float32')

# Arquitectura funcional (MLP)
in_dense = tf.keras.layers.Input(shape=(784,), name='input_dense')
h1 = tf.keras.layers.Dense(128, activation='relu', name='densa_1')(in_dense)
h2 = tf.keras.layers.Dense(64, activation='relu', name='densa_2')(h1)
out_dense = tf.keras.layers.Dense(10, activation='softmax', name='output_dense')(h2)

model_dense = tf.keras.Model(inputs=in_dense, outputs=out_dense, name='MNIST_DNN')
model_dense.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
```

**Cómo funciona paso a paso:**
1. Cada imagen `28×28` se divide por `255.0` y se aplana a un vector de `784` píxeles.
2. Las capas densas con activación `ReLU` combinan todos los píxeles de forma global, sin conservar la vecindad espacial 2D.
3. La capa final con `Softmax` entrega una distribución de probabilidad sobre las 10 clases (`0` al `9`).

---

## 2. Sección 2: Clasificación MNIST con Red Convolucional (CNN 2D)

**Ficha técnica (`mnist_model_conv.keras`):**
- **Entrada:** `1` capa (`(28, 28, 1)` — tensor 2D en escala de grises).
- **Capas internas:** `2` bloques convolucionales (`Conv2D(32, 3×3, relu)` + `MaxPooling2D(2×2)` y `Conv2D(64, 3×3, relu)` + `MaxPooling2D(2×2)`) + `Flatten`.
- **Salida:** `1` capa `Dense(10, softmax)`.
- **Parámetros totales:** **50,186** (`mnist_model_conv.keras`).
- **Entrenamiento:** Optimizador `adam`, pérdida `sparse_categorical_crossentropy`.

```python
x_train_conv = (x_train_mnist / 255.0).reshape(-1, 28, 28, 1).astype('float32')

in_conv = tf.keras.layers.Input(shape=(28, 28, 1), name='input_conv')
c1 = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', strides=1, padding='same', name='conv1')(in_conv)
p1 = tf.keras.layers.MaxPooling2D((2, 2), name='maxpool1')(c1)
c2 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', strides=1, padding='same', name='conv2')(p1)
p2 = tf.keras.layers.MaxPooling2D((2, 2), name='maxpool2')(c2)

flat = tf.keras.layers.Flatten(name='flatten')(p2)
out_conv = tf.keras.layers.Dense(10, activation='softmax', name='output_conv')(flat)
```

**Cómo funciona paso a paso:**
1. `conv1` aplica 32 filtros `3×3` con `padding='same'` para detectar bordes y trazos manteniendo el tamaño `28×28`.
2. `maxpool1` reduce la resolución espacial a la mitad (`14×14`), aportando invarianza a pequeños desplazamientos.
3. `conv2` y `maxpool2` extraen patrones de mayor nivel en `64` mapas de `7×7`, que luego `Flatten` convierte en `3,136` características para la clasificación final.

---

## 3. Sección 3: Regresión No Lineal (Función Coseno)

**Ficha técnica (`modelo_coseno_regresion.keras`):**
- **Entrada:** `1` capa (`(1,)` — valor escalar $x \in [-2, 2]$).
- **Capas ocultas:** `5` capas densas (`10 swish → 32 relu → 64 relu → 32 swish → 32 tanh`).
- **Salida:** `1` capa `Dense(1, linear)` (valor continuo $y$).
- **Parámetros totales:** **5,653**.
- **Entrenamiento:** `1000` épocas, `Adam(lr=0.01)`, pérdida `mse`, métrica `mae`.

```python
inputs_cos = tf.keras.layers.Input(shape=(1,), name='input_cos')
d1 = tf.keras.layers.Dense(10, activation='swish', name='d1')(inputs_cos)
d2 = tf.keras.layers.Dense(32, activation='relu', name='d2')(d1)
d3 = tf.keras.layers.Dense(64, activation='relu', name='d3')(d2)
d4 = tf.keras.layers.Dense(32, activation='swish', name='d4')(d3)
d5 = tf.keras.layers.Dense(32, activation='tanh', name='d5')(d4)
outputs_cos = tf.keras.layers.Dense(1, activation='linear', name='output_cos')(d5)

model_cos = tf.keras.Model(inputs=inputs_cos, outputs=outputs_cos, name='modelo_coseno_profundo')
model_cos.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), loss='mse', metrics=['mae'])
```

**Cómo funciona paso a paso:**
1. Se genera la señal $y = \cos(2\pi f x)$ con $f = 2$ y $f_s = 100$, dividida en 80% entrenamiento y 20% prueba.
2. Las activaciones mixtas (`swish`, `relu`, `tanh`) permiten aproximar la curvatura periódica de la onda.
3. La salida `linear` predice valores reales continuos sin acotar el rango, optimizada con Error Cuadrático Medio (`MSE`).

---

## 4. Sección 4: Series de Tiempo Complejas (Comparativa de 5 Modelos)

**Configuración común del ventaneo:**
- **Entrada:** ventana de `w_comp = 1000` pasos históricos.
- **Salida:** horizonte directo de `p_comp = 200` pasos futuros (`Dense(200, linear)`).
- **Señal:** tendencia lineal + dos estacionalidades (`sin` y `cos`) + ruido gaussiano normalizado.
- **Entrenamiento:** `15` épocas, `batch_size=32`, `Adam`, pérdida `mse`, métrica `mae`.

| Arquitectura | Entrada | Capas Internas | Salida | Parámetros |
| :--- | :--- | :--- | :--- | :---: |
| **DNN** (`dnn_compleja.keras`) | `(1000,)` | `Dense(128, relu) → Dense(64, relu)` | `Dense(200, linear)` | **149,384** |
| **CNN 1D** (`cnn1d_compleja.keras`) | `(1000, 1)` | `Conv1D(32, k=5) → MaxPool(2) → Conv1D(64, k=5) → Flatten → Dense(64)` | `Dense(200, linear)` | **2,071,560** |
| **SimpleRNN** (`rnn_compleja.keras`) | `(1000, 1)` | `SimpleRNN(64, tanh)` | `Dense(200, linear)` | **17,224** |
| **LSTM** (`lstm_compleja.keras`) | `(1000, 1)` | `LSTM(64, tanh)` | `Dense(200, linear)` | **29,896** |
| **GRU** (`gru_compleja.keras`) | `(1000, 1)` | `GRU(64, tanh)` | `Dense(200, linear)` | **25,864** |

```python
# Ejemplo representativo: LSTM vs DNN
in_lstm = tf.keras.layers.Input(shape=(w_comp, 1))
l1 = tf.keras.layers.LSTM(64, activation='tanh')(in_lstm)
out_lstm = tf.keras.layers.Dense(p_comp, activation='linear')(l1)
model_lstm = tf.keras.Model(inputs=in_lstm, outputs=out_lstm, name='LSTM_Compleja')
```

**Cómo funciona paso a paso:**
1. La serie se divide en pares `(ventana de 1000 puntos, siguientes 200 puntos)` y se separa en 80% train / 20% test.
2. **DNN** procesa toda la ventana como un vector plano; **CNN 1D** extrae patrones locales temporales con filtros 1D; **RNN, LSTM y GRU** procesan la secuencia paso a paso manteniendo un estado oculto (con compuertas de memoria en LSTM/GRU para dependencias largas).
3. Se evalúa tanto la **predicción directa** (los 200 puntos de una vez) como la **recursiva** (desplazando la ventana iterativamente).

---

## 5. Sección 5: Agente RAG Dual (Online Gemini + Local Ollama)

**Ficha técnica:**
- **Fragmentación (Chunking):** `PyPDFLoader` → `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`.
- **Base vectorial:** `Chroma` en memoria con recuperación top `k = 4`.
- **Modo Online:** `ChatGoogleGenerativeAI("gemini-3.5-flash-lite", temperature=0.1)` + `GoogleGenerativeAIEmbeddings("models/gemini-embedding-001")`.
- **Modo Local:** `ChatOllama("llama3.2:1b" / "llama3.2:3b" / "qwen2.5:1.5b" / "deepseek-r1:1.5b")` + `OllamaEmbeddings("nomic-embed-text")`.
- **Agente:** `Tool("BUSCAR_EN_PDF")` + `create_tool_calling_agent` + `AgentExecutor` + `MessagesPlaceholder("agent_scratchpad")`.

```python
# 1. Herramienta de búsqueda en ChromaDB
retriever = chroma_db.as_retriever(search_kwargs={"k": 4})

def buscar_en_pdf(query: str) -> str:
    resultados = retriever.invoke(query)
    return "\n\n".join(
        f"[Página {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in resultados
    )

tool_pdf = Tool(
    name="BUSCAR_EN_PDF",
    func=buscar_en_pdf,
    description=f"Usa esta herramienta para buscar en el documento sobre: {DOC_DESCRIPCION}.",
)

# 2. Prompt estricto y AgentExecutor
prompt = ChatPromptTemplate.from_messages([
    ("system", f"Eres un asistente técnico que SOLO responde usando el documento sobre: {DOC_DESCRIPCION}. Usa siempre BUSCAR_EN_PDF antes de responder. Si la respuesta no está en los fragmentos recuperados, di que no aparece en el documento."),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_tool_calling_agent(llm=llm, tools=[tool_pdf], prompt=prompt)
agent_executor = AgentExecutor(agent=agent, tools=[tool_pdf], verbose=True, handle_parsing_errors=True)
```

**Cómo funciona paso a paso:**
1. El PDF (ya sea `Manual_Maestro_Circuitos_y_Dispositivos.pdf` o uno subido por el usuario en Streamlit) se divide en fragmentos de `1000` caracteres con solapamiento de `150` y se indexa en `Chroma`.
2. Según el modo seleccionado (**Online** con API Key o **Local** con Ollama), se instancian los embeddings y el LLM correspondientes.
3. Ante cada pregunta, `AgentExecutor` invoca la herramienta `BUSCAR_EN_PDF`, recupera los 4 fragmentos más cercanos junto con su número de página y genera la respuesta restringida estrictamente a esa evidencia.
