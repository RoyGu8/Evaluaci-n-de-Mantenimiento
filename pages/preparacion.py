"""Página 3: Preparación de datos, limpieza, codificación y división entrenamiento/prueba."""

import pandas as pd
import streamlit as st

from utils import (
    FEATURE_COLUMNS,
    RESULTS_PATH,
    inject_custom_css,
    load_dataset,
    load_results,
    render_crisp_q,
    render_crisp_stepper,
    render_hero,
)

inject_custom_css()

render_hero(
    badge="CRISP-ML(Q) · Fase 2 · Preparación de los Datos",
    title="Limpieza, Selección de Variables y Transformaciones",
    subtitle=(
        "Auditoría de integridad de AI4I 2020, prevención estricta de fuga de información, "
        "codificación One-Hot de la categoría Type y división estratificada 80 / 20."
    ),
    tags=["0 Nulos · 0 Duplicados", "Sin Data Leakage", "Split Estratificado 80/20"],
)

render_crisp_stepper(active_phase=2)

if not RESULTS_PATH.exists():
    st.error("No se encontró `assets/resultados_modelo.json`. Ejecuta `entrenamiento.py` primero.")
    st.stop()

df = load_dataset()
res = load_results()
ds = res["dataset_summary"]

# 1. Auditoría de integridad
st.subheader("1. Auditoría de calidad y limpieza")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Valores faltantes", str(ds["missing_values_total"]))
c2.metric("Filas duplicadas", str(ds["duplicate_rows"]))
c3.metric("UDI duplicados", str(ds["duplicate_udi"]))
c4.metric("Product ID duplicados", str(ds["duplicate_product_id"]))

# Diagrama visual del pipeline de preparación
st.markdown(
    """
    <div class="arch-flow">
        <div class="arch-node">
            <div class="arch-node-step">Etapa 1 · Auditoría</div>
            <div class="arch-node-title">Integridad 100 %</div>
            <div class="arch-node-desc">0 valores nulos y 0 filas duplicadas en 10.000 ciclos reales.</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Etapa 2 · Filtrado</div>
            <div class="arch-node-title">6 Entradas Limpias</div>
            <div class="arch-node-desc">Exclusión de UDI, Product ID y diagnósticos TWF/HDF/PWF/OSF/RNF.</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Etapa 3 · Codificación</div>
            <div class="arch-node-title">OneHotEncoder</div>
            <div class="arch-node-desc">Transforma <code>Type</code> (L, M, H) en 3 columnas binarias + 5 numéricas.</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Etapa 4 · Partición</div>
            <div class="arch-node-title">Split 80 / 20</div>
            <div class="arch-node-desc">8.000 entrenamiento / 2.000 prueba con <code>stratify=y</code> y <code>random_state=42</code>.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Selección y prevención de fuga de datos
st.subheader("2. Prevención de fuga de información (Data Leakage)")
col_in, col_out = st.columns(2)
with col_in:
    st.markdown(
        """
        <div class="info-card">
            <h4>✅ Variables predictoras retenidas (6)</h4>
            <p>Únicamente variables físicas medibles antes de una posible avería:</p>
            <ul>
                <li><code>Type</code> · <code>Air temperature [K]</code> · <code>Process temperature [K]</code></li>
                <li><code>Rotational speed [rpm]</code> · <code>Torque [Nm]</code> · <code>Tool wear [min]</code></li>
            </ul>
            <p style="margin-bottom:0;"><strong>Objetivo:</strong> <code>Machine failure</code> (0 = Normal, 1 = Falla).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_out:
    st.markdown(
        """
        <div class="info-card">
            <h4>🚫 Variables excluidas (7)</h4>
            <ul>
                <li><code>UDI</code> y <code>Product ID</code>: identificadores administrativos sin valor físico predictivo.</li>
                <li><code>TWF</code>, <code>HDF</code>, <code>PWF</code>, <code>OSF</code> y <code>RNF</code>: indicadores de diagnóstico posteriores a la falla; incluirlos causaría <strong>fuga de información</strong>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 3. Ejemplo real de codificación OneHotEncoder y tabla de división
st.subheader("3. Codificación OneHotEncoder y división estratificada")
sample_raw = df[FEATURE_COLUMNS].drop_duplicates(subset=["Type"]).sort_values("Type").reset_index(drop=True)
sample_encoded = pd.get_dummies(sample_raw, columns=["Type"], dtype=int)
ordered_cols = ["Type_H", "Type_L", "Type_M"] + [c for c in FEATURE_COLUMNS if c != "Type"]
sample_encoded = sample_encoded[ordered_cols]

tab_enc, tab_split, tab_just = st.tabs(
    ["🔄 Transformación OneHotEncoder", "✂️ Partición 80 / 20 estratificada", "📘 Justificación técnica"]
)

with tab_enc:
    col_raw, col_enc = st.columns(2)
    with col_raw:
        st.caption("Entrada original (6 columnas):")
        st.dataframe(sample_raw, use_container_width=True, hide_index=True)
    with col_enc:
        st.caption("Salida del ColumnTransformer (8 columnas):")
        st.dataframe(sample_encoded, use_container_width=True, hide_index=True)

with tab_split:
    split_df = pd.DataFrame(
        [
            {
                "Subconjunto": "Entrenamiento (80 %)",
                "Registros": ds["train_size"],
                "Fallas (1)": ds["train_failures"],
                "Operación normal (0)": ds["train_size"] - ds["train_failures"],
                "Proporción de fallas": f"{ds['train_failures'] / ds['train_size'] * 100:.2f}%",
            },
            {
                "Subconjunto": "Prueba (20 %)",
                "Registros": ds["test_size"],
                "Fallas (1)": ds["test_failures"],
                "Operación normal (0)": ds["test_size"] - ds["test_failures"],
                "Proporción de fallas": f"{ds['test_failures'] / ds['test_size'] * 100:.2f}%",
            },
        ]
    )
    st.dataframe(split_df, use_container_width=True, hide_index=True)

with tab_just:
    st.markdown(
        """
        - **Pipeline integrado:** encapsula `ColumnTransformer` + `RandomForestClassifier` para garantizar idéntico preprocesamiento en entrenamiento y en la web.
        - **OneHotEncoder (`handle_unknown="ignore"`):** evita asignar orden numérico artificial a `L`, `M` y `H`.
        - **Variables numéricas sin escalado (`passthrough`):** los árboles de decisión dividen mediante umbrales físicos directos y preservan las unidades reales (`K`, `rpm`, `Nm`, `min`).
        - **Estratificación (`stratify=y`):** mantiene exactamente el `3,39 %` de fallas en ambos subconjuntos con `random_state=42`.
        """
    )

render_crisp_q(
    "Fase 2 · Preparación de los Datos",
    "Se verificó la ausencia de nulos y duplicados, la exclusión de las 7 columnas con riesgo de identificación o fuga de información y la preservación exacta de la tasa de fallas (3,39 %) en entrenamiento (8.000) y prueba (2.000).",
)
