# Guía Técnica y Explicación Paso a Paso del Código

Documento de apoyo para exposición en GitHub basado en [ministcode.ipynb](ministcode.ipynb) y [app_streamlit.py](app_streamlit.py). Incluye la ficha técnica de cada modelo (capas y parámetros exactos de los archivos en `modelos/`), fragmentos clave y los conceptos fundamentales para defender cada módulo.

---

## Tabla de Contenidos

1. [Sección 1: Clasificación MNIST con Red Densa (DNN / MLP)](#1-sección-1-clasificación-mnist-con-red-densa-dnn--mlp)
2. [Sección 2: Clasificación MNIST con Red Convolucional (CNN 2D)](#2-sección-2-clasificación-mnist-con-red-convolucional-cnn-2d)
3. [Sección 3: Regresión No Lineal (Función Coseno)](#3-sección-3-regresión-no-lineal-función-coseno)
4. [Sección 4: Series de Tiempo Complejas (DNN, CNN 1D, SimpleRNN, LSTM, GRU)](#4-sección-4-series-de-tiempo-complejas-dnn-cnn-1d-simplernn-lstm-gru)
5. [Sección 5: Agente RAG Dual (Online Gemini + Local Ollama) + Skill y Arnés](#5-sección-5-agente-rag-dual-online-gemini--local-ollama--skill-y-arnés)

---

## 1. Sección 1: Clasificación MNIST con Red Densa (DNN / MLP)

**Ficha técnica (`modelos/mnist_model.keras`):**
- **Entrada:** `1` capa (`784` valores — imagen `28×28` aplanada y normalizada a `[0, 1]`).
- **Capas ocultas:** `2` capas `Dense(64, relu)` *(en el cuaderno se define `[128, 64]` para entrenamiento desde cero)*.
- **Salida:** `1` capa `Dense(10, softmax)` (probabilidad para los dígitos `0–9`).
- **Parámetros totales:** **55,050**.
- **Entrenamiento:** Optimizador `adam`, pérdida `sparse_categorical_crossentropy`, `15` épocas, `batch_size=64`.

```python
x_train_dense = (x_train_mnist / 255.0).reshape(-1, 784).astype('float32')

in_dense = tf.keras.layers.Input(shape=(784,), name='input_dense')
h1 = tf.keras.layers.Dense(128, activation='relu', name='densa_1')(in_dense)
h2 = tf.keras.layers.Dense(64, activation='relu', name='densa_2')(h1)
out_dense = tf.keras.layers.Dense(10, activation='softmax', name='output_dense')(h2)

model_dense = tf.keras.Model(inputs=in_dense, outputs=out_dense, name='MNIST_DNN')
model_dense.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
```

**Conceptos clave (Secciones 1 y 2):**
- **`ReLU` ($\max(0, x)$):** anula valores negativos y deja pasar positivos; evita el desvanecimiento del gradiente y acelera el entrenamiento.
- **`Softmax`:** transforma los 10 valores de salida en probabilidades que suman `1.0`.
- **`Adam`:** optimizador adaptativo que combina *Momentum* y *RMSProp* para ajustar el paso de cada peso automáticamente.
- **`sparse_categorical_crossentropy`:** función de pérdida para clasificación multiclase cuando las etiquetas son enteros (`0..9`) en lugar de vectores *one-hot*.
- **`Accuracy` vs. realidad:** mide solo el porcentaje de aciertos totales; no refleja confianza ni generalización ante fotos reales con ruido o descentradas (por eso es clave el preprocesamiento con OpenCV).

---

## 2. Sección 2: Clasificación MNIST con Red Convolucional (CNN 2D)

**Ficha técnica (`modelos/mnist_model_conv.keras`):**
- **Entrada:** `1` capa (`(28, 28, 1)` — tensor espacial 2D con `1` canal en escala de grises).
- **Capas internas:** `2` bloques convolucionales (`Conv2D(32, 3×3, relu)` + `MaxPooling2D(2×2)` y `Conv2D(64, 3×3, relu)` + `MaxPooling2D(2×2)`) + `Flatten`.
- **Salida:** `1` capa `Dense(10, softmax)`.
- **Parámetros totales:** **50,186**.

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

**Conceptos clave de la CNN:**
- **Por qué entra `(28, 28, 1)`:** `Conv2D` conserva la geometría 2D y exige la dimensión de canales (`1` para escala de grises, `3` para RGB).
- **`MaxPooling2D((2, 2))`:** toma el máximo de cada bloque `2×2`, reduciendo la resolución a la mitad (`28×28 → 14×14 → 7×7`) y dando invarianza a pequeños desplazamientos.
- **Por qué `Flatten` acá no pierde la relación espacial:** las capas `Conv2D` y `MaxPooling2D` ya extrajeron los rasgos espaciales antes del `Flatten`; el aplanado solo empaqueta esos mapas de características (`3,136` valores) para la capa `Dense(10)`.

---

## 3. Sección 3: Regresión No Lineal (Función Coseno)

**Ficha técnica (`modelos/modelo_coseno_regresion.keras`):**
- **Entrada:** `1` capa (`(1,)` — valor escalar $x \in [-2, 2]$ con $f_s = 1000$).
- **Capas ocultas:** `3` capas densas de `64` neuronas con activación `selu`.
- **Salida:** `1` capa `Dense(1)` lineal (valor continuo $y$).
- **Parámetros totales:** **8,513**.
- **Entrenamiento:** `400` épocas, `batch_size=32`, optimizador `adam`, pérdida `mse`, métrica `mae`.

```python
inputs_cos = tf.keras.layers.Input(shape=(1,))
d1 = tf.keras.layers.Dense(64, activation="selu")(inputs_cos)
d2 = tf.keras.layers.Dense(64, activation="selu")(d1)
d3 = tf.keras.layers.Dense(64, activation="selu")(d2)
outputs_cos = tf.keras.layers.Dense(1)(d3)

model_cos = tf.keras.Model(inputs=inputs_cos, outputs=outputs_cos)
model_cos.compile(optimizer="adam", loss="mse", metrics=["mae"])
model_cos.fit(x_train, y_train, epochs=400, batch_size=32)
```

**Cómo funciona paso a paso:**
1. Se genera $y = \cos(2\pi f x)$ con $f = 2$ y $f_s = 1000$ (`4,000` puntos), dividida en `80%` entrenamiento y `20%` prueba.
2. Las `3` capas de `64` neuronas con `selu` (activación suave, continua y con valores negativos/positivos) ajustan los 8 ciclos de la onda sin saturarse.
3. La salida lineal predice valores continuos entre `-1` y `+1`, minimizando el Error Cuadrático Medio (`MSE`).

---

## 4. Sección 4: Series de Tiempo Complejas (DNN, CNN 1D, SimpleRNN, LSTM, GRU)

**Configuración del ventaneo y partición:**
- **Serie:** `40,000` puntos (`t ∈ [0, 400)` paso `0.01`) con tendencia + 2 estacionalidades + ruido gaussiano normalizado.
- **Ventaneo con `for`:** entrada `w_comp = 1000` pasos → horizonte `p_comp = 200` pasos futuros (`Dense(200, linear)`), avanzando de `200` en `200`.
- **Tramos en Streamlit:** **Train (`0%–70%`)**, **Validación (`70%–85%`)** y **Test (`85%–100%`)** para ubicar visualmente dónde cae cada ventana.

| Arquitectura | Entrada | Capas Internas | Salida | Parámetros |
| :--- | :--- | :--- | :--- | :---: |
| **DNN** (`modelos/dnn_compleja.keras`) | `(1000,)` | `Dense(128, relu) → Dense(64, relu)` | `Dense(200, linear)` | **149,384** |
| **CNN 1D** (`modelos/cnn1d_compleja.keras`) | `(1000, 1)` | `Conv1D(32, k=5) → MaxPool(2) → Conv1D(64, k=5) → Flatten → Dense(64)` | `Dense(200, linear)` | **2,071,560** |
| **SimpleRNN** (`modelos/rnn_compleja.keras`) | `(1000, 1)` | `SimpleRNN(64, tanh)` | `Dense(200, linear)` | **17,224** |
| **LSTM** (`modelos/lstm_compleja.keras`) | `(1000, 1)` | `LSTM(64, tanh)` | `Dense(200, linear)` | **29,896** |
| **GRU** (`modelos/gru_compleja.keras`) | `(1000, 1)` | `GRU(64, tanh)` | `Dense(200, linear)` | **25,864** |

**Qué es cada arquitectura:**
- **DNN (Red Densa):** conecta los `1,000` puntos todos contra todos sin noción de orden temporal.
- **CNN 1D:** desliza filtros de `5` pasos sobre el eje del tiempo para detectar patrones locales (pendientes, picos) de forma rápida.
- **SimpleRNN:** recorre la serie paso a paso guardando un estado oculto (*memoria corta*), aunque sufre para recordar dependencias lejanas.
- **LSTM (*Long Short-Term Memory*):** añade **3 compuertas** (olvido, entrada, salida) y una celda de memoria para retener tendencias y ciclos largos.
- **GRU (*Gated Recurrent Unit*):** versión simplificada de LSTM con **2 compuertas** (actualización y reinicio); logra precisión similar con menos parámetros (`25,864` vs `29,896`).

```python
in_lstm = tf.keras.layers.Input(shape=(w_comp, 1))
l1 = tf.keras.layers.LSTM(64, activation='tanh')(in_lstm)
out_lstm = tf.keras.layers.Dense(p_comp, activation='linear')(l1)
model_lstm = tf.keras.Model(inputs=in_lstm, outputs=out_lstm, name='LSTM_Compleja')
```

---

## 5. Sección 5: Agente RAG Dual (Online Gemini + Local Ollama) + Skill y Arnés

**Ficha técnica:**
- **Skill de comportamiento:** [skills/rag_agent_skill.md](skills/rag_agent_skill.md) cargada con `Path(...).read_text()` e inyectada con `{doc_description}`.
- **Arnés (*Guardrail* previo):** `_arnes_guardrail` evalúa si la pregunta pertenece al dominio del PDF (`SI` / `NO`) antes de invocar al agente.
- **Fragmentación (Chunking):** `PyPDFLoader` → `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`.
- **Base vectorial:** `Chroma` en memoria con recuperación top `k = 4`.
- **Modo Online:** `ChatGoogleGenerativeAI("gemini-3.5-flash-lite", temperature=0.1)` + `GoogleGenerativeAIEmbeddings("models/gemini-embedding-001")`.
- **Modo Local:** `ChatOllama("llama3.2:3b")` + `OllamaEmbeddings("nomic-embed-text")`.
- **Agente:** `Tool("BUSCAR_EN_PDF")` + `create_tool_calling_agent` + `AgentExecutor` + `MessagesPlaceholder("agent_scratchpad")`.

```python
skill_prompt = Path("skills/rag_agent_skill.md").read_text(encoding="utf-8").format(
    doc_description=doc_description
)

def _arnes_guardrail(query: str, doc_description: str, llm, agent_executor):
    decision = llm.invoke(
        f"Dominio permitido: {doc_description}\nPregunta: {query}\nResponde SI o NO."
    )
    if decision.content.strip().lower().startswith("no"):
        return {"output": f"Solo puedo responder sobre: {doc_description}"}
    return agent_executor.invoke({"input": query})
```

**Cómo funciona paso a paso:**
1. El PDF (ya sea `Manual_Maestro_Circuitos_y_Dispositivos.pdf` o uno subido por el usuario en Streamlit) se divide en fragmentos de `1000` caracteres con solapamiento de `150` y se indexa en `Chroma`.
2. Antes de consultar la base vectorial, el **arnés (`_arnes_guardrail`)** verifica si la pregunta corresponde al dominio del documento; si es ajena, responde el rechazo de inmediato sin gastar llamadas de herramientas.
3. Si pasa el arnés, `AgentExecutor` sigue las reglas de la **skill (`skills/rag_agent_skill.md`)**, invoca `BUSCAR_EN_PDF` para recuperar los 4 fragmentos más cercanos con su página y redacta la respuesta sustentada en esa evidencia.
