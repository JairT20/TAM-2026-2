import os
import sys

# Forzar backend PyTorch para Keras 3
os.environ["KERAS_BACKEND"] = "torch"

import cv2
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "modelos")
MODEL_DENSE_PATH = os.path.join(MODELS_DIR, "mnist_model.keras")
MODEL_CONV_PATH = os.path.join(MODELS_DIR, "mnist_model_conv.keras")
MODEL_COS_PATH = os.path.join(MODELS_DIR, "modelo_coseno_regresion.keras")
MANUAL_PDF_PATH = os.path.join(BASE_DIR, "Manual_Maestro_Circuitos_y_Dispositivos.pdf")

SERIES_MODELS = {
    "DNN": os.path.join(MODELS_DIR, "dnn_compleja.keras"),
    "CNN 1D": os.path.join(MODELS_DIR, "cnn1d_compleja.keras"),
    "Simple RNN": os.path.join(MODELS_DIR, "rnn_compleja.keras"),
    "LSTM": os.path.join(MODELS_DIR, "lstm_compleja.keras"),
    "GRU": os.path.join(MODELS_DIR, "gru_compleja.keras"),
}

st.set_page_config(
    page_title="Proyecto TAM - Deep Learning & Agente RAG",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Minimalist Roboto Thin/Light styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@100;300;400;500&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Roboto', -apple-system, BlinkMacSystemFont, sans-serif;
        font-weight: 300;
    }
    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        font-family: 'Roboto', sans-serif;
        font-weight: 300;
        letter-spacing: -0.02em;
    }
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    [data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.10);
        padding: 1rem 1.25rem;
        border-radius: 0.65rem;
    }
    [data-testid="stMetricValue"] {
        font-weight: 300;
    }
    .hero-card {
        padding: 1.4rem 1.75rem;
        border-radius: 0.75rem;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.10), rgba(56, 189, 248, 0.06));
        border: 1px solid rgba(16, 185, 129, 0.28);
        margin-bottom: 1.5rem;
    }
    .hero-card h1 {
        margin: 0 0 0.35rem 0;
        font-size: 2rem;
        font-weight: 300;
    }
    .hero-card p {
        margin: 0;
        opacity: 0.85;
        font-weight: 300;
    }
    </style>
    """,
    unsafe_allow_html=True
)

@st.cache_resource
def load_keras_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    return keras.saving.load_model(model_path)

def preprocess_opencv_single_digit(cv_img):
    """
    OpenCV preprocessing for a SINGLE handwritten digit:
    1. Background detection and Otsu / adaptive background subtraction.
    2. Connected components analysis to isolate the main digit and merge its strokes.
    3. Normalization and centering by Center of Mass (moments) on a 28x28 canvas.
    """
    if len(cv_img.shape) == 3:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv_img

    # 1. Background detection and binarization
    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_median = float(np.median(border_pixels))
    max_val = float(np.max(gray))
    bg_is_dark = (bg_median < 50) and (max_val - bg_median > 80)

    if bg_is_dark:
        _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        k_size = max(25, int(min(gray.shape[:2]) * 0.1) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
        bg = cv2.morphologyEx(gray, cv2.MORPH_DILATE, kernel)
        bg = cv2.medianBlur(bg, k_size)

        norm = cv2.divide(gray, bg, scale=255)
        p_paper = float(np.median(norm))
        p_dark = float(np.percentile(norm, 1))
        T = p_dark + 0.35 * (p_paper - p_dark)
        bin_img = (norm < T).astype(np.uint8) * 255

    # 2. Connected components to find the single main digit
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_img)
    if num_labels <= 1:
        return None, bin_img

    total_pixels = bin_img.shape[0] * bin_img.shape[1]
    min_area = max(40, int(total_pixels * 0.0003))

    valid_indices = [
        i for i in range(1, num_labels)
        if stats[i, cv2.CC_STAT_AREA] >= min_area
    ]

    if not valid_indices:
        valid_indices = [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]

    # Find the largest stroke of the digit
    main_idx = max(valid_indices, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    mx, my, mw, mh, _ = stats[main_idx]

    # Merge nearby disconnected strokes belonging to the same digit (e.g. crossbars in 4, 5, 7)
    x1, y1, x2, y2 = mx, my, mx + mw, my + mh
    pad = max(mw, mh) * 0.4
    for i in valid_indices:
        if i == main_idx:
            continue
        ix, iy, iw, ih, _ = stats[i]
        if not (ix > x2 + pad or ix + iw < x1 - pad or iy > y2 + pad or iy + ih < y1 - pad):
            x1 = min(x1, ix)
            y1 = min(y1, iy)
            x2 = max(x2, ix + iw)
            y2 = max(y2, iy + ih)

    w = x2 - x1
    h = y2 - y1

    # 3. Crop and resize maintaining aspect ratio into 20x20
    digit_crop = bin_img[y1:y2, x1:x2]
    dh, dw = digit_crop.shape
    if dh == 0 or dw == 0:
        return None, bin_img

    factor = 20.0 / max(dh, dw)
    new_w = max(1, int(round(dw * factor)))
    new_h = max(1, int(round(dh * factor)))
    resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    dilated = cv2.dilate(resized, np.ones((2, 2), np.uint8), iterations=1)

    # 4. Center by Center of Mass on a 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)
    canvas[(28 - new_h) // 2:(28 - new_h) // 2 + new_h, (28 - new_w) // 2:(28 - new_w) // 2 + new_w] = dilated

    M = cv2.moments(canvas)
    if M["m00"] > 0:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        shift_x = 14.0 - cx
        shift_y = 14.0 - cy
        T_mat = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, T_mat, (28, 28), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    input_vector = canvas.astype(np.float32).reshape(1, 784)
    return {
        "box": (int(x1), int(y1), int(w), int(h)),
        "canvas": canvas,
        "vector": input_vector
    }, bin_img


# Sidebar Navigation across the 5 Project Sections
st.sidebar.title("Navegación TAM")
modulo = st.sidebar.radio(
    "Seleccionar Módulo:",
    [
        "1 & 2. Clasificador MNIST (Densa & CNN)",
        "3. Regresión No Lineal (Coseno)",
        "4. Series de Tiempo Complejas",
        "5. Agente RAG (Circuitos y Dispositivos)"
    ]
)

st.sidebar.markdown("---")


# ==============================================================================
# MÓDULO 1 & 2: CLASIFICADOR MNIST (RED DENSA Y CONVOLUCIONAL 2D)
# ==============================================================================
if modulo == "1 & 2. Clasificador MNIST (Densa & CNN)":
    st.markdown(
        """
        <div class="hero-card">
            <h1>Clasificador de Dígitos MNIST</h1>
            <p>Reconocimiento de un único dígito manuscrito mediante <b>OpenCV</b> y redes neuronales <b>MLP / CNN (Keras & PyTorch)</b>.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Sidebar: Model Architecture Selection
    st.sidebar.header("Arquitectura del Modelo")
    model_choice = st.sidebar.selectbox(
        "Seleccionar Red:",
        [
            "Convolucional (CNN - 2 Conv [32, 64], 30 épocas)",
            "Densa (MLP - Capas Ocultas [64, 64])"
        ],
        index=0
    )
    is_cnn = "CNN" in model_choice
    selected_model_path = MODEL_CONV_PATH if is_cnn else MODEL_DENSE_PATH

    # Load model
    try:
        model = load_keras_model(selected_model_path)
    except Exception as e:
        st.error(f"Error al cargar el modelo ({selected_model_path}): {e}")
        st.stop()

    # Input mode selection
    st.sidebar.header("Opciones de Entrada")
    input_mode = st.sidebar.radio("Fuente de Imagen:", ["Subir Foto de Cuaderno", "Tomar Foto con Cámara"])

    uploaded_file = None
    if input_mode == "Subir Foto de Cuaderno":
        uploaded_file = st.sidebar.file_uploader(
            "Elegí una imagen (JPG, PNG, JPEG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"]
        )
    else:
        uploaded_file = st.sidebar.camera_input("Capturá el dígito con tu cámara")

    if uploaded_file is not None:
        # Read image into OpenCV format
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        cv_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if cv_img is None:
            st.error("No se pudo decodificar la imagen.")
            st.stop()

        with st.spinner("Procesando dígito con OpenCV y ejecutando inferencia..."):
            digit_item, bin_img = preprocess_opencv_single_digit(cv_img)

        if digit_item is None:
            st.warning("No se detectó un dígito claro en la imagen. Probá con mayor contraste o mejor iluminación.")
        else:
            canvas_float = digit_item["canvas"].astype(np.float32)
            if is_cnn:
                model_input = canvas_float.reshape(1, 28, 28, 1)
            else:
                model_input = canvas_float.reshape(1, 784)

            pred_probs = model.predict(model_input, verbose=0)[0]
            pred_digit = int(np.argmax(pred_probs))
            conf = float(pred_probs[pred_digit]) * 100

            # Annotate image
            annotated_img = cv_img.copy()
            x, y, w, h = digit_item["box"]
            cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (0, 220, 0), 3)
            cv2.putText(
                annotated_img,
                f"{pred_digit} ({conf:.1f}%)",
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 220, 0),
                2
            )
            annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

            # Main result metrics row
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric(
                    label="Dígito Detectado",
                    value=f"{pred_digit}"
                )
            with col_m2:
                st.metric(
                    label="Confianza de Predicción",
                    value=f"{conf:.1f}%"
                )
            with col_m3:
                st.metric(
                    label="Arquitectura Activa",
                    value="CNN 2D" if is_cnn else "MLP Densa"
                )

            st.markdown("---")

            # 3-column OpenCV pipeline visualizer
            col1, col2, col3 = st.columns([1.2, 1, 1])
            with col1:
                st.subheader("1. Detección Original")
                st.image(annotated_rgb, use_container_width=True)

            with col2:
                st.subheader("2. Máscara OpenCV")
                st.image(bin_img, use_container_width=True, caption="Binarización morfológica")

            with col3:
                st.subheader("3. Entrada 28×28")
                st.image(digit_item["canvas"], width=220, caption=f"Centrado por masa (Dígito {pred_digit})")

            # Probability distribution bar chart
            st.subheader("Distribución de Probabilidades (0 al 9)")
            df_probs = pd.DataFrame({
                "Dígito": [str(d) for d in range(10)],
                "Probabilidad (%)": pred_probs * 100
            })
            st.bar_chart(df_probs.set_index("Dígito"))

            # Inspección de Filtros y Feature Maps para la Red Convolucional
            if is_cnn:
                st.markdown("---")
                st.subheader("Inspección Convolucional: Filtros y Feature Maps")
                st.caption("Visualización de las representaciones y patrones internos aprendidos por la CNN para el dígito actual.")

                with st.expander("Ver Filtros (Kernels) y Mapas de Características", expanded=True):
                    conv_layers = [l for l in model.layers if isinstance(l, keras.layers.Conv2D) or "conv" in l.name.lower()]

                    if conv_layers:
                        tab_filt, tab_c1, tab_c2 = st.tabs([
                            "Filtros Aprendidos (Kernels C1)",
                            "Feature Maps - Capa 1 (32 mapas)",
                            "Feature Maps - Capa 2 (64 mapas)"
                        ])

                        with tab_filt:
                            st.markdown("**32 Filtros de 3×3 aprendidos por la primera capa (`conv1`):**")
                            try:
                                wc1 = conv_layers[0].get_weights()[0]
                                fig_filt, axes = plt.subplots(4, 8, figsize=(8, 4))
                                for idx, ax in enumerate(axes.flat):
                                    if idx < wc1.shape[-1]:
                                        ax.imshow(wc1[:, :, 0, idx], cmap="viridis")
                                    ax.axis("off")
                                fig_filt.tight_layout()
                                st.pyplot(fig_filt)
                                plt.close(fig_filt)
                            except Exception as e:
                                st.warning(f"No se pudieron visualizar los filtros: {e}")

                        with tab_c1:
                            try:
                                model_conv1 = keras.Model(inputs=model.inputs, outputs=conv_layers[0].output)
                                y_conv1 = model_conv1.predict(model_input, verbose=0)
                                st.markdown(f"**Activaciones generadas por `{conv_layers[0].name}`:**")
                                st.caption(f"32 mapas de características de {y_conv1.shape[1]}×{y_conv1.shape[2]} píxeles")
                                fig_c1, axes = plt.subplots(4, 8, figsize=(10, 5))
                                for idx, ax in enumerate(axes.flat):
                                    if idx < y_conv1.shape[-1]:
                                        ax.imshow(y_conv1[0, :, :, idx], cmap="gray")
                                    ax.axis("off")
                                fig_c1.tight_layout()
                                st.pyplot(fig_c1)
                                plt.close(fig_c1)
                            except Exception as e:
                                st.warning(f"No se pudieron generar los feature maps de la capa 1: {e}")

                        if len(conv_layers) > 1:
                            with tab_c2:
                                try:
                                    model_conv2 = keras.Model(inputs=model.inputs, outputs=conv_layers[1].output)
                                    y_conv2 = model_conv2.predict(model_input, verbose=0)
                                    st.markdown(f"**Activaciones generadas por `{conv_layers[1].name}`:**")
                                    st.caption(f"64 mapas de características de {y_conv2.shape[1]}×{y_conv2.shape[2]} píxeles (tras Max-Pooling)")
                                    fig_c2, axes = plt.subplots(8, 8, figsize=(10, 10))
                                    for idx, ax in enumerate(axes.flat):
                                        if idx < y_conv2.shape[-1]:
                                            ax.imshow(y_conv2[0, :, :, idx], cmap="gray")
                                        ax.axis("off")
                                    fig_c2.tight_layout()
                                    st.pyplot(fig_c2)
                                    plt.close(fig_c2)
                                except Exception as e:
                                    st.warning(f"No se pudieron generar los feature maps de la capa 2: {e}")
    else:
        st.info("Subí una foto de un único dígito en tu cuaderno o capturalo con la cámara.")


# ==============================================================================
# MÓDULO 3: REGRESIÓN NO LINEAL (APROXIMACIÓN DEL COSENO - 400 ÉPOCAS)
# ==============================================================================
elif modulo == "3. Regresión No Lineal (Coseno)":
    st.title("Regresión No Lineal: Función Coseno")
    st.markdown(r"Aproximación continua de $y = \cos(2\pi f x)$ ($f=2$, $f_s=1000$) mediante red neuronal con **3 capas ocultas de 64 neuronas (`selu`)** entrenada con **Adam + MSE** durante **400 épocas**.")

    try:
        model_cos = load_keras_model(MODEL_COS_PATH)
    except Exception as e:
        st.error(f"No se encontró el modelo de regresión ({MODEL_COS_PATH}): {e}")
        st.stop()

    x_val = st.slider("Seleccioná un valor de entrada $x$ para evaluar:", min_value=-2.0, max_value=2.0, value=0.25, step=0.01)

    y_real_pt = float(np.cos(2 * np.pi * 2 * x_val))
    y_pred_pt = float(model_cos.predict(np.array([[x_val]], dtype=np.float32), verbose=0)[0][0])
    err_abs = abs(y_real_pt - y_pred_pt)

    c1, c2, c3 = st.columns(3)
    c1.metric("Valor Real cos(4πx)", f"{y_real_pt:.4f}")
    c2.metric("Predicción del Modelo", f"{y_pred_pt:.4f}")
    c3.metric("Error Absoluto (MAE)", f"{err_abs:.4f}")

    # Full curve plot + Train/Test partition view
    show_split = st.checkbox("Mostrar partición Train (80%) / Test (20%)", value=True)
    x_grid = np.arange(-2, 2, 1 / 1000).reshape(-1, 1).astype(np.float32)
    y_real_curve = np.cos(2 * np.pi * 2 * x_grid)
    y_pred_curve = model_cos.predict(x_grid, verbose=0)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(x_grid, y_real_curve, label="Señal Coseno Real", color="#10B981", linewidth=2, alpha=0.8)

    if show_split:
        rng_split = np.random.RandomState(42)
        perm = rng_split.permutation(len(x_grid))
        cut_tr = int(0.8 * len(x_grid))
        tr_idx, te_idx = perm[:cut_tr], perm[cut_tr:]
        ax.scatter(x_grid[tr_idx[::4]], y_real_curve[tr_idx[::4]], color="#F59E0B", s=10, alpha=0.35, label="Train (80%)")
        ax.scatter(x_grid[te_idx[::2]], y_real_curve[te_idx[::2]], color="#38BDF8", s=12, alpha=0.55, label="Test (20%)")

    ax.plot(x_grid, y_pred_curve, label="Predicción Red Neuronal", color="#EF4444", linestyle="--", linewidth=2)
    ax.scatter([x_val], [y_pred_pt], color="#FFFFFF", edgecolor="#38BDF8", linewidth=2, s=90, zorder=5, label=f"Punto evaluado (x={x_val:.2f})")
    ax.set_title("Regresión Continua: Señal Real vs Predicción (400 épocas)")
    ax.set_xlabel("x")
    ax.set_ylabel("Amplitud")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)


# ==============================================================================
# MÓDULO 4: SERIES DE TIEMPO COMPLEJAS (VENTANEO W=1000 -> P=200)
# ==============================================================================
elif modulo == "4. Series de Tiempo Complejas":
    st.title("Series de Tiempo Complejas (Tendencia + Estacionalidad + Ruido)")
    st.markdown("Comparación de **5 arquitecturas** (**DNN, CNN 1D, SimpleRNN, LSTM, GRU**) prediciendo los próximos **200 pasos** a partir de una ventana de **1000 puntos**.")

    st.sidebar.header("Configuración de Señal")
    seed = st.sidebar.number_input("Semilla aleatoria (Ruido):", min_value=0, max_value=9999, value=42, step=1)
    selected_models = st.sidebar.multiselect(
        "Modelos a comparar:",
        list(SERIES_MODELS.keys()),
        default=list(SERIES_MODELS.keys())
    )

    # Generate the complex signal (matching ministcode Section 4)
    np.random.seed(int(seed))
    t_complex = np.arange(0, 400, 0.01)
    trend = 0.005 * t_complex
    seasonality_1 = np.sin(2 * np.pi * 0.1 * t_complex)
    seasonality_2 = 0.5 * np.cos(2 * np.pi * 0.5 * t_complex)
    noise = np.random.normal(0, 0.15, size=t_complex.shape)
    y_complex = trend + seasonality_1 + seasonality_2 + noise
    y_complex = (y_complex - np.mean(y_complex)) / np.std(y_complex)

    w_comp, p_comp = 1000, 200
    x_all_c, y_all_c = [], []
    for i in range(0, y_complex.shape[0] - w_comp - p_comp, p_comp):
        x_all_c.append(y_complex[i : i + w_comp])
        y_all_c.append(y_complex[i + w_comp : i + w_comp + p_comp])

    x_all_c = np.array(x_all_c, dtype=np.float32)
    y_all_c = np.array(y_all_c, dtype=np.float32)

    if "ts_win_idx" not in st.session_state:
        st.session_state.ts_win_idx = min(10, len(x_all_c) - 1)

    col_ctrl1, col_ctrl2 = st.columns([3, 1])
    with col_ctrl2:
        if st.button("Ventana Aleatoria"):
            st.session_state.ts_win_idx = int(np.random.randint(0, len(x_all_c)))
    with col_ctrl1:
        win_idx = st.slider(
            f"Índice de ventana (desplazamiento de {p_comp} en {p_comp}):",
            min_value=0,
            max_value=len(x_all_c) - 1,
            key="ts_win_idx"
        )

    offset = win_idx * p_comp
    n_total = len(y_complex)
    tr_end = int(0.70 * n_total)
    val_end = int(0.85 * n_total)

    if offset + w_comp <= tr_end:
        tramo = "Train (0%–70%)"
    elif offset + w_comp <= val_end:
        tramo = "Validación (70%–85%)"
    else:
        tramo = "Test (85%–100%)"

    st.caption(
        f"Ventana #{win_idx} ({tramo}): entrada `[{offset} : {offset + w_comp}]` → objetivo `[{offset + w_comp} : {offset + w_comp + p_comp}]`"
    )

    # Full series context plot showing Train / Valid / Test and sliding window position
    fig_ctx, ax_ctx = plt.subplots(figsize=(12, 2.8))
    ax_ctx.plot(y_complex, color="#94A3B8", linewidth=0.6, alpha=0.75, label="Serie completa")
    ax_ctx.axvspan(0, tr_end, color="#10B981", alpha=0.08, label="Train (70%)")
    ax_ctx.axvspan(tr_end, val_end, color="#F59E0B", alpha=0.10, label="Validación (15%)")
    ax_ctx.axvspan(val_end, n_total, color="#38BDF8", alpha=0.10, label="Test (15%)")
    ax_ctx.axvspan(offset, offset + w_comp, color="#EF4444", alpha=0.28, label="Ventana entrada (1000)")
    ax_ctx.axvspan(offset + w_comp, offset + w_comp + p_comp, color="#22C55E", alpha=0.40, label="Horizonte predicción (200)")
    ax_ctx.set_title("Posición de la Ventana Deslizante en la Serie Completa (Train / Validación / Test)")
    ax_ctx.set_xlabel("Índice temporal")
    ax_ctx.set_ylabel("Amplitud")
    ax_ctx.legend(loc="upper left", ncol=3, fontsize=8)
    ax_ctx.grid(True, alpha=0.25)
    st.pyplot(fig_ctx)
    plt.close(fig_ctx)

    input_seq = x_all_c[win_idx]
    target_seq = y_all_c[win_idx]

    if not selected_models:
        st.warning("Seleccioná al menos un modelo en la barra lateral para evaluar.")
    else:
        fig, ax = plt.subplots(figsize=(12, 5))
        t_in = np.arange(0, w_comp)
        t_pred = np.arange(w_comp, w_comp + p_comp)

        ax.plot(t_in, input_seq, label="Ventana de Entrada (1000 puntos)", color="black", alpha=0.65)
        ax.plot(t_pred, target_seq, label="Señal Real Esperada (200 puntos)", color="green", linewidth=2.5, linestyle="--")

        metrics_rows = []
        for m_name in selected_models:
            m_path = SERIES_MODELS[m_name]
            try:
                m_obj = load_keras_model(m_path)
                if m_name == "DNN":
                    pred = m_obj.predict(input_seq.reshape(1, w_comp), verbose=0)[0]
                else:
                    pred = m_obj.predict(input_seq.reshape(1, w_comp, 1), verbose=0)[0]

                mse_val = float(np.mean((target_seq - pred) ** 2))
                mae_val = float(np.mean(np.abs(target_seq - pred)))
                metrics_rows.append({"Modelo": m_name, "MSE": round(mse_val, 5), "MAE": round(mae_val, 5)})
                ax.plot(t_pred, pred, label=f"{m_name} (MAE: {mae_val:.3f})", alpha=0.85)
            except Exception as e:
                st.error(f"Error cargando {m_name} ({m_path}): {e}")

        ax.set_title("Pronóstico Multi-Paso: Entrada vs Real vs Modelos")
        ax.set_xlabel("Pasos Temporales")
        ax.set_ylabel("Amplitud Normalizada")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

        if metrics_rows:
            st.subheader("Comparativa de Desempeño en esta Ventana")
            df_metrics = pd.DataFrame(metrics_rows).sort_values("MAE")
            st.dataframe(df_metrics, use_container_width=True, hide_index=True)


# ==============================================================================
# MÓDULO 5: AGENTE RAG DE CIRCUITOS Y DISPOSITIVOS (ONLINE + LOCAL)
# ==============================================================================
elif modulo == "5. Agente RAG (Circuitos y Dispositivos)":
    import hashlib
    import tempfile

    st.title("Agente RAG: Circuitos y Dispositivos Electrónicos")
    st.markdown(
        "Asistente inteligente con **LangChain `AgentExecutor` + ChromaDB**, compatible con "
        "**Google Gemini (Online)** y **Ollama (Local)**, usando el Manual Maestro o cualquier PDF."
    )

    def _resolve_gemini_api_key():
        try:
            if "GEMINI_API_KEY" in st.secrets:
                return st.secrets["GEMINI_API_KEY"]
        except Exception:
            pass
        if os.environ.get("GEMINI_API_KEY"):
            return os.environ.get("GEMINI_API_KEY")
        return st.sidebar.text_input(
            "Google AI Studio API Key:",
            type="password",
            help="Guardala en st.secrets['GEMINI_API_KEY'] para dejarla fija."
        )

    def _load_rag_backend(mode, g_api_key, ollama_llm_model, ollama_embed_model):
        if mode == "Online (Google Gemini)":
            from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=g_api_key
            )
            llm = ChatGoogleGenerativeAI(
                model="gemini-3.5-flash-lite",
                google_api_key=g_api_key,
                temperature=0.1
            )
            return embeddings, llm

        try:
            from langchain_ollama import ChatOllama, OllamaEmbeddings
        except ImportError:
            from langchain_community.chat_models import ChatOllama
            from langchain_community.embeddings import OllamaEmbeddings

        embeddings = OllamaEmbeddings(model=ollama_embed_model)
        llm = ChatOllama(model=ollama_llm_model, temperature=0.1)
        return embeddings, llm

    def _build_vectorstore(pdf_bytes, pdf_path, embeddings):
        from langchain_chroma import Chroma
        from langchain_community.document_loaders import PyPDFLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        temp_path = None
        try:
            if pdf_bytes is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(pdf_bytes)
                    temp_path = tmp_file.name
                target_path = temp_path
            else:
                target_path = pdf_path

            docs = PyPDFLoader(target_path).load()
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            split_docs = splitter.split_documents(docs)
            return Chroma.from_documents(documents=split_docs, embedding=embeddings)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def _load_rag_skill(doc_description: str) -> str:
        from pathlib import Path
        skill_path = Path(BASE_DIR) / "skills" / "rag_agent_skill.md"
        if skill_path.exists():
            return skill_path.read_text(encoding="utf-8").format(doc_description=doc_description)
        return (
            f"Eres un asistente técnico que SOLO responde usando el documento sobre: {doc_description}. "
            "Responde en español. Cuando necesites evidencia del documento, usa siempre BUSCAR_EN_PDF antes de responder. "
            "Si la respuesta no está en los fragmentos recuperados, di que no aparece en el documento. No inventes."
        )

    def _arnes_guardrail(query: str, doc_description: str, llm, agent_executor):
        """Pre-execution guardrail harness: filters out-of-domain queries before invoking the RAG agent."""
        guard_prompt = (
            f"Dominio permitido del documento: {doc_description}.\n"
            f"Pregunta del usuario: {query}\n\n"
            "Analiza si la pregunta pertenece al dominio del documento o solicita información sobre él. "
            "Responde únicamente con una palabra: SI o NO."
        )
        decision_msg = llm.invoke(guard_prompt)
        decision = _extract_text(getattr(decision_msg, "content", decision_msg)).strip().lower()
        first_token = decision.split()[0].strip(".,:;!") if decision.split() else ""
        if first_token == "no":
            return {
                "output": (
                    f"Lo siento, solo puedo responder preguntas relacionadas con el documento cargado "
                    f"({doc_description})."
                ),
                "blocked_by_arnes": True,
            }
        result = agent_executor.invoke({"input": query})
        return {"output": _extract_text(result.get("output", result)), "blocked_by_arnes": False}

    def _build_pdf_agent(vectorstore, llm, doc_description, pages_tracker):
        from langchain_core.messages import ToolMessage
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
        from langchain_core.tools import Tool

        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

        def buscar_en_pdf(query: str) -> str:
            results = retriever.invoke(query)
            if not results:
                return "No se encontraron fragmentos relevantes en el documento."
            chunks = []
            for doc in results:
                page_num = str(doc.metadata.get("page", 0) + 1)
                pages_tracker.add(page_num)
                chunks.append(f"[Página {page_num}] {doc.page_content}")
            return "\n\n".join(chunks)

        tool_pdf = Tool(
            name="BUSCAR_EN_PDF",
            func=buscar_en_pdf,
            description=f"Usa esta herramienta para buscar en el documento sobre: {doc_description}. La entrada debe ser una pregunta en español.",
        )

        system_text = _load_rag_skill(doc_description)

        try:
            from langchain.agents import AgentExecutor, create_tool_calling_agent
        except ImportError:
            try:
                from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
            except ImportError:
                AgentExecutor = None
                create_tool_calling_agent = None

        if AgentExecutor is not None and create_tool_calling_agent is not None:
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_text),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])
            agent = create_tool_calling_agent(llm=llm, tools=[tool_pdf], prompt=prompt)
            return AgentExecutor(
                agent=agent,
                tools=[tool_pdf],
                verbose=False,
                handle_parsing_errors=True,
            )

        # Fallback for LangChain 1.x environments without langchain-classic installed
        class _ToolCallingFallback:
            def invoke(self, inputs):
                prompt = ChatPromptTemplate.from_messages([
                    ("system", system_text),
                    ("human", "{input}"),
                ])
                messages = prompt.format_messages(input=inputs["input"])
                llm_with_tools = llm.bind_tools([tool_pdf])
                for _ in range(4):
                    ai_msg = llm_with_tools.invoke(messages)
                    messages.append(ai_msg)
                    if not getattr(ai_msg, "tool_calls", None):
                        return {"output": ai_msg.content}
                    for tc in ai_msg.tool_calls:
                        query_arg = tc.get("args", {}).get("__arg1") or tc.get("args", {}).get("query") or str(tc.get("args", ""))
                        obs = buscar_en_pdf(query_arg)
                        messages.append(ToolMessage(content=obs, tool_call_id=tc["id"]))
                return {"output": messages[-1].content}

        return _ToolCallingFallback()

    # Sidebar: Backend & Document configuration
    st.sidebar.header("Configuración del Agente")
    backend_mode = st.sidebar.radio(
        "Motor del Agente:",
        ["Online (Google Gemini)", "Local (Ollama)"],
        index=0
    )

    api_key = None
    ollama_llm = "llama3.2:3b"
    ollama_embed = "nomic-embed-text"

    if backend_mode == "Online (Google Gemini)":
        api_key = _resolve_gemini_api_key()
        if not api_key:
            st.info("Ingresá tu API Key de Google AI Studio en la barra lateral (o configurala en `st.secrets`) para usar el modo Online.")
            st.stop()
    else:
        available_ollama = ["llama3.2:3b", "llama3.2:1b", "qwen2.5:1.5b", "deepseek-r1:1.5b"]
        try:
            import ollama as _ollama_pkg
            listed = [
                m.model for m in _ollama_pkg.list().models
                if "embed" not in m.model
            ]
            if listed:
                available_ollama = listed
        except Exception:
            pass

        ollama_llm = st.sidebar.selectbox(
            "Modelo LLM (Ollama):",
            available_ollama,
            index=0
        )
        ollama_embed = st.sidebar.text_input("Modelo Embeddings (Ollama):", value="nomic-embed-text")
        st.sidebar.caption("Requiere Ollama ejecutándose localmente (`ollama serve`).")

    st.sidebar.subheader("Documento PDF")
    pdf_source = st.sidebar.radio(
        "Fuente del PDF:",
        ["Manual Maestro (por defecto)", "Subir otro PDF"],
        index=0
    )

    uploaded_pdf = None
    pdf_bytes = None
    doc_description = "Circuitos Eléctricos y Dispositivos Electrónicos (Ley de Ohm, Kirchhoff, Thévenin, circuitos RC/RL/RLC, diodos y transistores)"

    if pdf_source == "Manual Maestro (por defecto)":
        if not os.path.exists(MANUAL_PDF_PATH):
            st.error(f"No se encontró el archivo PDF del manual en: {MANUAL_PDF_PATH}")
            st.stop()
        source_signature = f"default|{MANUAL_PDF_PATH}|{backend_mode}|{ollama_embed}"
    else:
        uploaded_pdf = st.sidebar.file_uploader("Sube tu PDF", type="pdf")
        doc_description = st.sidebar.text_input(
            "Descripción del PDF",
            placeholder="Ej: Apuntes de álgebra lineal o manual de laboratorio"
        )
        if not uploaded_pdf or not doc_description.strip():
            st.info("Subí un archivo PDF y escribí una breve descripción en la barra lateral para inicializar el agente.")
            st.stop()
        pdf_bytes = uploaded_pdf.getvalue()
        pdf_hash = hashlib.md5(pdf_bytes).hexdigest()
        source_signature = f"upload|{pdf_hash}|{backend_mode}|{ollama_embed}"

    try:
        embeddings, llm = _load_rag_backend(backend_mode, api_key, ollama_llm, ollama_embed)
        if st.session_state.get("rag_signature") != source_signature:
            with st.spinner("Indexando PDF en ChromaDB..."):
                st.session_state.rag_vectorstore = _build_vectorstore(
                    pdf_bytes=pdf_bytes,
                    pdf_path=MANUAL_PDF_PATH if pdf_bytes is None else None,
                    embeddings=embeddings
                )
                st.session_state.rag_signature = source_signature
    except ImportError as ie:
        st.error(f"Faltan librerías de LangChain/Chroma/Ollama/Gemini en el entorno: {ie}")
        st.code("pip install langchain langchain-community langchain-core langchain-chroma langchain-google-genai langchain-ollama chromadb pypdf")
        st.stop()
    except Exception as e:
        st.error(f"Error inicializando el Agente RAG ({backend_mode}): {e}")
        st.stop()

    consulted_pages = set()
    agent_executor = _build_pdf_agent(
        vectorstore=st.session_state.rag_vectorstore,
        llm=llm,
        doc_description=doc_description.strip(),
        pages_tracker=consulted_pages
    )

    def _extract_text(content):
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and "text" in block:
                    parts.append(str(block["text"]))
                elif isinstance(block, str):
                    parts.append(block)
            return "\n".join(parts) if parts else str(content)
        return str(content)

    # Chat UI
    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = [
            {"role": "assistant", "content": "¡Hola! Soy tu asistente RAG. Preguntame lo que necesites sobre el documento cargado."}
        ]

    for msg in st.session_state.rag_messages:
        with st.chat_message(msg["role"]):
            st.markdown(_extract_text(msg["content"]))

    if user_q := st.chat_input("Escribí tu consulta sobre el documento..."):
        st.session_state.rag_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner(f"Consultando el documento con {backend_mode}..."):
                consulted_pages.clear()
                response = _arnes_guardrail(
                    query=user_q,
                    doc_description=doc_description.strip(),
                    llm=llm,
                    agent_executor=agent_executor,
                )
                answer = _extract_text(response.get("output", response))
                st.markdown(answer)

                if consulted_pages:
                    sorted_pages = sorted(consulted_pages, key=lambda p: int(p) if p.isdigit() else 0)
                    st.caption(f"Páginas del documento consultadas: {', '.join(sorted_pages)}")
                elif response.get("blocked_by_arnes"):
                    st.caption("Consulta filtrada por el arnés de dominio antes de invocar el agente.")

        st.session_state.rag_messages.append({"role": "assistant", "content": answer})


# Footer in Sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("**Integrantes:**")
st.sidebar.markdown("• **Jair Telpiz**  \n• **Nathalia Mora**")
st.sidebar.caption("Teoría de Aprendizaje de Máquinas (TAM)")
