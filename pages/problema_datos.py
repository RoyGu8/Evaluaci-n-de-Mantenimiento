"""Página 2: Problema industrial, criterio de éxito, descripción del dataset y análisis exploratorio."""

import pandas as pd
import streamlit as st

from utils import (
    ASSETS_DIR,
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
    badge="CRISP-ML(Q) · Fase 1 · Comprensión del Negocio y de los Datos",
    title="Problema y Datos",
    subtitle=(
        "Definición de la decisión preventiva, criterio de éxito medible y exploración estadística "
        "sobre los 10.000 registros reales del dataset AI4I 2020 de maquinaria industrial."
    ),
    tags=["UCI Machine Learning Repository", "10.000 registros × 14 columnas", "Tasa de fallas: 3,39 %"],
)

render_crisp_stepper(active_phase=1)

df = load_dataset()

# 1. Decisión que se apoya y criterio de éxito medible
col_p1, col_p2 = st.columns(2)
with col_p1:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-label">Necesidad y decisión operativa</div>
            <h4>Qué decisión apoya el sistema</h4>
            <p style="margin-bottom:0;">
                Decidir con anticipación si un equipo industrial requiere <strong>programar inspección técnica y
                mantenimiento preventivo</strong>, revisar sus parámetros operativos o continuar con el plan regular,
                evitando tanto paradas no programadas por avería como reemplazos innecesarios por calendario fijo.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_p2:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-label">Importancia preventiva</div>
            <h4>Por qué priorizar la sensibilidad (Recall)</h4>
            <p style="margin-bottom:0;">
                En mantenimiento industrial el costo de omitir una falla real (falso negativo) supera ampliamente
                al costo de realizar una inspección preventiva adicional (falso positivo), ya que una avería en
                plena operación daña la pieza, la herramienta y detiene la línea productiva.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="success-box">
        <div class="panel-label">Criterio de éxito medible (Fase 1)</div>
        <div style="font-size:0.94rem; color:#0F172A; line-height:1.5;">
            Sobre el conjunto de prueba reservado (20 % estratificado, sin fuga de información), el modelo debe alcanzar:
            <strong>(1) Recall ≥ 75,0 %</strong> en la clase de fallas (<code>Machine failure = 1</code>),
            <strong>(2) Accuracy global ≥ 90,0 %</strong> y
            <strong>(3) ROC-AUC ≥ 0,85</strong>.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Resumen del dataset
st.subheader("Origen y dimensiones del conjunto de datos")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Registros totales", f"{df.shape[0]:,}".replace(",", "."))
k2.metric("Columnas originales", str(df.shape[1]))
k3.metric("Fallas registradas (1)", f"{int((df['Machine failure'] == 1).sum()):,}".replace(",", "."))
k4.metric("Proporción de fallas", f"{(df['Machine failure'].mean() * 100):.2f}%")

st.caption(
    "Fuente oficial: AI4I 2020 Predictive Maintenance Dataset · UCI Machine Learning Repository "
    "(https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)."
)

# 3. Diccionario y estadísticas
st.subheader("Variables y análisis estadístico")
tab_dict, tab_stats, tab_sample = st.tabs(
    ["Diccionario de variables (14)", "Estadísticas descriptivas", "Distribución por Type y muestra"]
)

with tab_dict:
    diccionario = pd.DataFrame(
        [
            {"Variable": "UDI", "Tipo": "Entero", "Rol en el modelo": "Excluida (ID)", "Significado": "Identificador secuencial único (1 a 10.000)."},
            {"Variable": "Product ID", "Tipo": "Texto", "Rol en el modelo": "Excluida (ID)", "Significado": "Código de pieza compuesto por variante (L, M, H) y serie."},
            {"Variable": "Type", "Tipo": "Categórica (L, M, H)", "Rol en el modelo": "Entrada (1/6)", "Significado": "Calidad del producto: Low (L, ~60 %), Medium (M, ~30 %) o High (H, ~10 %)."},
            {"Variable": "Air temperature [K]", "Tipo": "Numérica (K)", "Rol en el modelo": "Entrada (2/6)", "Significado": "Temperatura ambiental alrededor de la máquina (~300 K)."},
            {"Variable": "Process temperature [K]", "Tipo": "Numérica (K)", "Rol en el modelo": "Entrada (3/6)", "Significado": "Temperatura interna del proceso (~10 K sobre la ambiental)."},
            {"Variable": "Rotational speed [rpm]", "Tipo": "Numérica (rpm)", "Rol en el modelo": "Entrada (4/6)", "Significado": "Velocidad angular de rotación del eje principal en revoluciones por minuto."},
            {"Variable": "Torque [Nm]", "Tipo": "Numérica (Nm)", "Rol en el modelo": "Entrada (5/6)", "Significado": "Par motor o fuerza de torsión aplicada durante el corte."},
            {"Variable": "Tool wear [min]", "Tipo": "Numérica (min)", "Rol en el modelo": "Entrada (6/6)", "Significado": "Desgaste acumulado en la herramienta de corte."},
            {"Variable": "Machine failure", "Tipo": "Binaria (0 / 1)", "Rol en el modelo": "Objetivo", "Significado": "Indica ocurrencia de falla (1 = Falla, 0 = Operación normal)."},
            {"Variable": "TWF / HDF / PWF / OSF / RNF", "Tipo": "Binarias (0 / 1)", "Rol en el modelo": "Excluidas (Fuga)", "Significado": "Modos de diagnóstico posteriores a la falla (desgaste, calor, potencia, sobreesfuerzo, aleatoria)."},
        ]
    )
    st.dataframe(diccionario, use_container_width=True, hide_index=True)

with tab_stats:
    numeric_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    stats_df = df[numeric_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats_df.columns = ["Conteo", "Media", "Desv. Est.", "Mínimo", "Q1 (25%)", "Mediana (50%)", "Q3 (75%)", "Máximo"]
    st.dataframe(stats_df.round(2), use_container_width=True)

with tab_sample:
    c_type, c_sample = st.columns([1, 2])
    with c_type:
        type_summary = (
            df.groupby("Type")
            .agg(Registros=("Machine failure", "count"), Fallas=("Machine failure", "sum"))
            .assign(Tasa_Falla_Pct=lambda d: (d["Fallas"] / d["Registros"] * 100).round(2))
        )
        st.dataframe(type_summary, use_container_width=True)
    with c_sample:
        st.dataframe(df.head(8), use_container_width=True, hide_index=True)

# 4. Gráficos exploratorios
st.subheader("Análisis exploratorio visual (EDA)")
if RESULTS_PATH.exists():
    _ = load_results()
    g1, g2 = st.columns(2)
    with g1:
        img1 = ASSETS_DIR / "eda_distribucion_fallas.png"
        if img1.exists():
            st.image(str(img1), caption="Desequilibrio de Machine failure (96,61 % vs 3,39 %) y tasa por Type.", use_container_width=True)
    with g2:
        img3 = ASSETS_DIR / "eda_correlacion.png"
        if img3.exists():
            st.image(str(img3), caption="Correlación de Pearson entre variables físicas y Machine failure.", use_container_width=True)

    img2 = ASSETS_DIR / "eda_sensores_por_falla.png"
    if img2.exists():
        st.image(str(img2), caption="Distribución de variables operativas según ocurrencia de falla.", use_container_width=True)
else:
    st.warning("Ejecuta primero `entrenamiento.py` para generar los gráficos exploratorios en `assets/`.")

render_crisp_q(
    "Fase 1 · Comprensión del Negocio y de los Datos",
    "Se verificó que el archivo ai4i2020.csv contiene los 10.000 registros y 14 columnas requeridos para respaldar la decisión de mantenimiento preventivo y se fijaron umbrales medibles de éxito (Recall >= 75 %, Accuracy >= 90 %, ROC-AUC >= 0,85).",
)
