"""Aplicación principal Streamlit: Sistema Inteligente de Evaluación de Mantenimiento Preventivo en Maquinaria Industrial."""

import pandas as pd
import streamlit as st

from utils import (
    RESULTS_PATH,
    inject_custom_css,
    load_results,
    render_crisp_q,
    render_crisp_stepper,
    render_home_hero,
    render_sidebar_brand,
)

st.set_page_config(
    page_title="Mantenimiento Preventivo Industrial · CRISP-ML(Q)",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_inicio() -> None:
    """Página 1: Inicio — Portada ejecutiva, necesidad atendida, autoría y mapa CRISP-ML(Q)."""
    inject_custom_css()

    render_home_hero(
        title="Sistema Inteligente de Evaluación de Mantenimiento Preventivo en Maquinaria Industrial",
        subtitle=(
            "Herramienta de apoyo a la toma de decisiones que estima el riesgo de falla a partir de variables "
            "operativas reales para definir cuándo programar una inspección técnica o mantenimiento preventivo."
        ),
    )

    render_crisp_stepper(active_phase=1)

    if RESULTS_PATH.exists():
        res = load_results()
        metrics = res["test_metrics"]
        ds = res["dataset_summary"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Ciclos históricos (UCI)", f"{ds['n_rows']:,}".replace(",", "."))
        k2.metric("Variables de entrada", str(len(res["features"])))
        k3.metric("Recall en fallas", f"{metrics['recall_failure']:.1%}")
        k4.metric("ROC-AUC en prueba", f"{metrics['roc_auc']:.4f}")

    # Necesidad que se resuelve y ficha académica
    col_left, col_right = st.columns([1.3, 1])
    with col_left:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-label">Necesidad que se resuelve</div>
                <h4>Decisión oportuna de mantenimiento preventivo en planta industrial</h4>
                <p style="margin-bottom:0;">
                    Determinar antes de que ocurra una avería qué maquinaria industrial requiere inspección técnica
                    o mantenimiento preventivo según su temperatura, velocidad de rotación, torque y desgaste acumulado,
                    reduciendo paradas no programadas y evitando recambios prematuros por calendario fijo.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_right:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-label">Ficha académica</div>
                <h4>Datos del proyecto</h4>
                <p style="margin-bottom:0;">
                    <strong>Autor:</strong> Roy Gustavo Narvaez Aruquipa<br>
                    <strong>Asignatura:</strong> Tecnologías Emergentes I<br>
                    <strong>Unidad 4:</strong> Fundamentos de Machine Learning · CRISP-ML(Q)<br>
                    <strong>Dataset:</strong> AI4I 2020 Predictive Maintenance (UCI)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Flujo operativo
    st.subheader("Flujo del sistema de evaluación")
    st.markdown(
        """
        <div class="arch-flow">
            <div class="arch-node">
                <div class="arch-node-step">01 · Entrada</div>
                <div class="arch-node-title">Parámetros operativos</div>
                <div class="arch-node-desc">Tipo de producto, temperaturas, RPM, torque y desgaste de herramienta.</div>
            </div>
            <div class="arch-node">
                <div class="arch-node-step">02 · Pipeline</div>
                <div class="arch-node-title">Preprocesamiento</div>
                <div class="arch-node-desc">OneHotEncoder sobre <code>Type</code> sin variables diagnósticas posteriores.</div>
            </div>
            <div class="arch-node">
                <div class="arch-node-step">03 · Inferencia</div>
                <div class="arch-node-title">Random Forest</div>
                <div class="arch-node-desc">Modelo de 300 árboles entrenado con balanceo sobre 8.000 ciclos reales.</div>
            </div>
            <div class="arch-node">
                <div class="arch-node-step">04 · Acción</div>
                <div class="arch-node-title">Nivel Preventivo</div>
                <div class="arch-node-desc">Clasificación en Riesgo Bajo, Moderado o Elevado con recomendación técnica.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Resumen de las 6 fases CRISP-ML(Q)
    st.subheader("Documentación del ciclo CRISP-ML(Q)")
    fases_df = pd.DataFrame(
        [
            {"Fase": "1. Comprensión del negocio y datos", "Sección": "Problema y datos", "Resumen": "Decisión preventiva, criterio de éxito medible (Recall >= 75 %, Accuracy >= 90 %), 10.000 registros UCI."},
            {"Fase": "2. Preparación de los datos", "Sección": "Preparación de datos", "Resumen": "Auditoría sin nulos ni duplicados, exclusión de fuga de datos, OneHotEncoder y split 80/20 estratificado."},
            {"Fase": "3. Modelado", "Sección": "Modelo de Machine Learning", "Resumen": "Random Forest Classifier con class_weight='balanced', min_samples_leaf=2 y random_state=42."},
            {"Fase": "4. Evaluación", "Sección": "Evaluación del modelo", "Resumen": "Verificación en 2.000 registros de prueba: Recall 77,94 %, Accuracy 97,40 %, matriz de confusión."},
            {"Fase": "5. Despliegue", "Sección": "Evaluación de mantenimiento", "Resumen": "Formulario operativo conectado a modelo_fallas.pkl con 3 casos de prueba reales y recomendaciones."},
            {"Fase": "6. Monitoreo y mantenimiento", "Sección": "Monitoreo", "Resumen": "Vigilancia de Data/Concept Drift (PSI > 0.20, caída de Recall > 5 pp) y control humano obligatorio."},
        ]
    )
    st.dataframe(fases_df, use_container_width=True, hide_index=True)

    render_crisp_q(
        "Fase 1 · Comprensión del Negocio y Alcance",
        "Se verificó la alineación entre el objetivo de evaluación de mantenimiento preventivo en maquinaria industrial, el criterio de éxito medible definido y la exclusión de variables diagnósticas posteriores a la falla.",
    )


pages = [
    st.Page(render_inicio, title="Inicio", icon=":material/home:", default=True),
    st.Page("pages/problema_datos.py", title="Problema y datos", icon=":material/analytics:"),
    st.Page("pages/preparacion.py", title="Preparación de datos", icon=":material/tune:"),
    st.Page("pages/modelo.py", title="Modelo de Machine Learning", icon=":material/account_tree:"),
    st.Page("pages/evaluacion.py", title="Evaluación del modelo", icon=":material/assessment:"),
    st.Page("pages/probar_modelo.py", title="Evaluación de mantenimiento", icon=":material/build_circle:"),
    st.Page("pages/monitoreo.py", title="Monitoreo", icon=":material/monitor_heart:"),
]

with st.sidebar:
    render_sidebar_brand()

pg = st.navigation(pages)
pg.run()
