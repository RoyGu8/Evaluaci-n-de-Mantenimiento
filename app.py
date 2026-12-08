"""Aplicación principal Streamlit: Sistema Inteligente de Evaluación de Mantenimiento Preventivo en Fresadoras Industriales CNC."""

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
    page_title="Mantenimiento Preventivo CNC · CRISP-ML(Q)",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_inicio() -> None:
    """Página 1: Inicio — Portada ejecutiva, propósito y ciclo CRISP-ML(Q)."""
    inject_custom_css()

    render_home_hero(
        title="Sistema Inteligente de Evaluación de Mantenimiento Preventivo en Fresadoras Industriales CNC",
        subtitle=(
            "Plataforma de ingeniería basada en Machine Learning (Random Forest) que analiza parámetros "
            "operativos reales de fresadoras industriales para estimar el riesgo de falla y orientar "
            "decisiones oportunas de inspección y mantenimiento preventivo."
        ),
    )

    render_crisp_stepper(active_phase=1)

    if RESULTS_PATH.exists():
        res = load_results()
        metrics = res["test_metrics"]
        ds = res["dataset_summary"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Ciclos históricos (UCI)", f"{ds['n_rows']:,}".replace(",", "."))
        k2.metric("Sensores / Variables", str(len(res["features"])))
        k3.metric("Recall detección de fallas", f"{metrics['recall_failure']:.1%}")
        k4.metric("ROC-AUC en prueba", f"{metrics['roc_auc']:.4f}")

    # Bloque de propósito y arquitectura operativa
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown(
            """
            <div class="info-card">
                <h4>🏭 Propósito y alcance industrial</h4>
                <p>
                    Las fresadoras industriales CNC operan sometidas a variaciones de temperatura térmica,
                    velocidad de husillo, par motor y desgaste progresivo de la herramienta de corte.
                    Este sistema evalúa el estado operativo a partir de <strong>6 variables físicas</strong>
                    disponibles antes de una avería y traduce el riesgo estimado en tres niveles accionables:
                    <strong>Riesgo bajo</strong>, <strong>Riesgo moderado</strong> y <strong>Riesgo elevado</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_right:
        st.markdown(
            """
            <div class="info-card">
                <h4>🎯 Valor frente al mantenimiento tradicional</h4>
                <p>
                    El mantenimiento reactivo provoca paradas no planificadas y daños mecánicos severos, mientras
                    que el mantenimiento por calendario fijo sustituye herramientas aún útiles. Al estimar el riesgo
                    con datos reales del repositorio <em>AI4I 2020</em>, el equipo técnico prioriza inspecciones
                    preventivas exactamente cuando la condición operativa lo amerita.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Diagrama visual del flujo de ingeniería
    st.subheader("🔄 Flujo operativo de evaluación")
    st.markdown(
        """
        <div class="arch-flow">
            <div class="arch-node">
                <div class="arch-node-step">Paso 01 · Captura</div>
                <div class="arch-node-title">Telemetría CNC</div>
                <div class="arch-node-desc">Tipo de producto, temperaturas, RPM, torque y desgaste acumulado de herramienta.</div>
            </div>
            <div class="arch-node">
                <div class="arch-node-step">Paso 02 · Preproceso</div>
                <div class="arch-node-title">Pipeline Validado</div>
                <div class="arch-node-desc">Codificación One-Hot de <code>Type</code> sin variables de diagnóstico posterior.</div>
            </div>
            <div class="arch-node">
                <div class="arch-node-step">Paso 03 · Inferencia</div>
                <div class="arch-node-title">Random Forest (300)</div>
                <div class="arch-node-desc">Estimación del riesgo de falla entrenada con balanceo sobre 10.000 ciclos reales.</div>
            </div>
            <div class="arch-node">
                <div class="arch-node-step">Paso 04 · Decisión</div>
                <div class="arch-node-title">Plan Preventivo</div>
                <div class="arch-node-desc">Clasificación visual en Riesgo Bajo, Moderado o Elevado con acción recomendada.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Tarjetas visuales de las 6 fases CRISP-ML(Q)
    st.subheader("📐 Metodología CRISP-ML(Q) en seis fases")
    fases_cards = [
        ("Fase 1 · Negocio y Datos", "Comprensión del mantenimiento CNC, 10.000 registros AI4I 2020 y análisis exploratorio."),
        ("Fase 2 · Preparación", "Auditoría sin nulos ni duplicados, prevención de data leakage, OneHotEncoder y split 80/20."),
        ("Fase 3 · Modelado", "Pipeline Scikit-learn con Random Forest balanceado y validación cruzada estratificada."),
        ("Fase 4 · Evaluación", "Verificación real en prueba (2.000 registros): Recall 77,94 %, Accuracy 97,40 %, ROC-AUC 0,9620."),
        ("Fase 5 · Despliegue", "Evaluador operativo en tiempo real conectado al modelo .pkl con recomendaciones por riesgo."),
        ("Fase 6 · Monitoreo", "Indicadores de deriva (PSI/KS), umbrales de reentrenamiento y control humano obligatorio."),
    ]
    r1 = st.columns(3)
    r2 = st.columns(3)
    for col, (ftitle, fdesc) in zip(r1 + r2, fases_cards):
        with col:
            st.markdown(
                f"""
                <div class="info-card">
                    <h4>{ftitle}</h4>
                    <p style="margin-bottom:0;">{fdesc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    edited_team = st.data_editor(
        st.session_state["team_members"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="team_editor",
    )
    st.session_state["team_members"] = edited_team

    render_crisp_q(
        "Fase 1 · Comprensión del Negocio y Alcance",
        "Se verificó la alineación entre el objetivo de evaluación de mantenimiento preventivo en fresadoras CNC, la variable objetivo binaria histórica (Machine failure) y la exclusión de variables de diagnóstico posteriores a la falla.",
    )


pages = [
    st.Page(render_inicio, title="Inicio", icon="🏭", default=True),
    st.Page("pages/problema_datos.py", title="Problema y datos", icon="📊"),
    st.Page("pages/preparacion.py", title="Preparación de datos", icon="🧹"),
    st.Page("pages/modelo.py", title="Modelo de Machine Learning", icon="🌲"),
    st.Page("pages/evaluacion.py", title="Evaluación del modelo", icon="📈"),
    st.Page("pages/probar_modelo.py", title="Evaluación de mantenimiento", icon="🔧"),
    st.Page("pages/monitoreo.py", title="Monitoreo", icon="🛡️"),
]

with st.sidebar:
    render_sidebar_brand()

pg = st.navigation(pages)
pg.run()
