# Proyecto TAM: Deep Learning, Series de Tiempo y Agente RAG

Aplicación web desarrollada para **Teoría de Aprendizaje de Máquinas (TAM)** que integra cinco módulos de inteligencia artificial en una sola interfaz interactiva en **Streamlit**.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://jairt20-tam-2026-2-streamlit-app-82vlb5.streamlit.app)

---

## Integrantes

- **Jair Telpiz**
- **Nathalia Mora**

**Materia:** Teoría de Aprendizaje de Máquinas (TAM) — Universidad Nacional de Colombia

---

## Demo y Documentación Técnica

- **Aplicación en vivo (Streamlit Cloud):** [Abrir Proyecto TAM](https://jairt20-tam-2026-2-streamlit-app-82vlb5.streamlit.app)
- **Explicación detallada del código, capas y parámetros:** [EXPLICACION_CODIGO.md](EXPLICACION_CODIGO.md)

---

## Resumen de los 5 Módulos

| Módulo | Objetivo | Tecnología / Modelos |
| :--- | :--- | :--- |
| **1. MNIST Densa (MLP)** | Clasificación de dígitos manuscritos (`0–9`) | Keras + OpenCV (`mnist_model.keras`) |
| **2. MNIST CNN 2D** | Clasificación espacial e inspección de filtros y *feature maps* | `Conv2D` + `MaxPooling2D` (`mnist_model_conv.keras`) |
| **3. Regresión Coseno** | Aproximación no lineal continua de $y = \cos(2\pi f x)$ | Red profunda `swish / relu / tanh` (`modelo_coseno_regresion.keras`) |
| **4. Series de Tiempo** | Pronóstico multi-paso (1000 → 200) sobre tendencia + estacionalidad + ruido | DNN, CNN 1D, SimpleRNN, LSTM, GRU |
| **5. Agente RAG Dual** | Consulta sobre PDF con **Skill** ([skills/rag_agent_skill.md](skills/rag_agent_skill.md)) y **Arnés** de dominio | LangChain `AgentExecutor` + ChromaDB (Online Gemini / Local Ollama) |

---

## Estructura Principal

- `app_streamlit.py`: Aplicación web completa con los 5 módulos.
- `ministcode.ipynb`: Cuaderno Jupyter organizado en 5 secciones.
- [EXPLICACION_CODIGO.md](EXPLICACION_CODIGO.md): Guía técnica paso a paso para exposición.
- [skills/rag_agent_skill.md](skills/rag_agent_skill.md): Skill de instrucciones estrictas del Agente RAG.
- `Manual_Maestro_Circuitos_y_Dispositivos.pdf`: Documento base por defecto del Agente RAG.
- `*.keras`: Pesos entrenados de los 8 modelos de Deep Learning.

---

## Ejecución Local

```bash
# Activar entorno e iniciar la app
.venv/bin/streamlit run app_streamlit.py
```

*(Para usar el modo **Local (Ollama)** en el Módulo 5, asegurate de tener `ollama serve` corriendo con `llama3.2:3b` y `nomic-embed-text` descargados).*
