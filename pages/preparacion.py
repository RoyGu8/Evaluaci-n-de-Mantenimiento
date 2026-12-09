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
    title="Preparación de Datos",
    subtitle=(
        "Auditoría de integridad de AI4I 2020, exclusión de variables con fuga de información, "
        "codificación One-Hot de Type y división estratificada 80 / 20."
    ),
    tags=["0 Nulos · 0 Duplicados", "Sin Data Leakage", "Split 80/20 Estratificado"],
)

render_crisp_stepper(active_phase=2)

if not RESULTS_PATH.exists():
    st.error("No se encontró `assets/resultados_modelo.json`. Ejecuta `entrenamiento.py` primero.")
    st.stop()

df = load_dataset()
res = load_results()
ds = res["dataset_summary"]

# 1. Auditoría
st.subheader("Auditoría de calidad y flujo de preparación")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Valores faltantes", str(ds["missing_values_total"]))
c2.metric("Filas duplicadas", str(ds["duplicate_rows"]))
c3.metric("UDI duplicados", str(ds["duplicate_udi"]))
c4.metric("Product ID duplicados", str(ds["duplicate_product_id"]))

st.markdown(
    """
    <div class="arch-flow">
        <div class="arch-node">
            <div class="arch-node-step">Etapa 01 · Auditoría</div>
            <div class="arch-node-title">Integridad completa</div>
            <div class="arch-node-desc">0 valores nulos y 0 duplicados en 10.000 ciclos; no requiere imputación.</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Etapa 02 · Selección</div>
            <div class="arch-node-title">6 Entradas físicas</div>
            <div class="arch-node-desc">Exclusión de UDI, Product ID y diagnósticos TWF, HDF, PWF, OSF, RNF.</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Etapa 03 · Codificación</div>
            <div class="arch-node-title">OneHotEncoder</div>
            <div class="arch-node-desc">Convierte <code>Type</code> (L, M, H) en 3 columnas binarias + 5 numéricas.</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Etapa 04 · Partición</div>
            <div class="arch-node-title">Split 80 / 20</div>
            <div class="arch-node-desc">8.000 entrenamiento y 2.000 prueba con <code>stratify=y</code> y <code>random_state=42</code>.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Prevención de fuga de datos
st.subheader("Selección de variables y prevención de fuga de datos")
col_in, col_out = st.columns(2)
with col_in:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-label">Entradas del modelo (6)</div>
            <h4>Variables operativas retenidas</h4>
            <p>Únicamente variables medibles antes de una falla mecánica:</p>
            <ul style="margin-bottom:0;">
                <li><code>Type</code> · <code>Air temperature [K]</code> · <code>Process temperature [K]</code></li>
                <li><code>Rotational speed [rpm]</code> · <code>Torque [Nm]</code> · <code>Tool wear [min]</code></li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_out:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-label">Columnas excluidas (7)</div>
            <h4>Prevención de Data Leakage</h4>
            <ul style="margin-bottom:0;">
                <li><code>UDI</code> y <code>Product ID</code>: identificadores sin valor físico generalizable.</li>
                <li><code>TWF</code>, <code>HDF</code>, <code>PWF</code>, <code>OSF</code>, <code>RNF</code>: banderas diagnósticas generadas tras ocurrir la falla.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 3. Detalles de codificación y partición
st.subheader("Transformaciones aplicadas")
sample_raw = df[FEATURE_COLUMNS].drop_duplicates(subset=["Type"]).sort_values("Type").reset_index(drop=True)
sample_encoded = pd.get_dummies(sample_raw, columns=["Type"], dtype=int)
ordered_cols = ["Type_H", "Type_L", "Type_M"] + [c for c in FEATURE_COLUMNS if c != "Type"]
sample_encoded = sample_encoded[ordered_cols]

tab_enc, tab_split, tab_just = st.tabs(
    ["Codificación OneHotEncoder", "División 80 / 20 estratificada", "Justificación de transformaciones"]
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
    just_df = pd.DataFrame(
        [
            {"Transformación": "Revisión de nulos y duplicados", "Justificación": "Se confirmó integridad total (0 nulos, 0 duplicados) evitando imputaciones innecesarias."},
            {"Transformación": "Exclusión de IDs y TWF/HDF/PWF/OSF/RNF", "Justificación": "Evita memorización de códigos y fuga de información posterior a la falla."},
            {"Transformación": "OneHotEncoder(handle_unknown='ignore')", "Justificación": "Convierte Type (L, M, H) en columnas binarias sin imponer orden numérico artificial."},
            {"Transformación": "Passthrough en variables numéricas", "Justificación": "Los árboles de Random Forest son invariantes al escalado y conservan las unidades físicas reales."},
            {"Transformación": "train_test_split(..., stratify=y, random_state=42)", "Justificación": "Preserva la tasa real de 3,39 % de fallas en ambos conjuntos con reproducibilidad exacta."},
        ]
    )
    st.dataframe(just_df, use_container_width=True, hide_index=True)

render_crisp_q(
    "Fase 2 · Preparación de los Datos",
    "Se verificó que no existen datos faltantes ni duplicados y que la variable objetivo junto con las banderas diagnósticas posteriores quedan excluidas de las entradas, manteniendo la tasa real de 3,39 % de fallas en entrenamiento y prueba.",
)
