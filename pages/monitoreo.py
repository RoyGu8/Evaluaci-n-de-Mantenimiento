"""Página 7: Monitoreo, mantenimiento continuo, ética y confiabilidad del sistema."""

import pandas as pd
import streamlit as st

from utils import (
    inject_custom_css,
    render_crisp_q,
    render_crisp_stepper,
    render_hero,
)

inject_custom_css()

render_hero(
    badge="CRISP-ML(Q) · Fase 6 · Monitoreo y Mantenimiento",
    title="Monitoreo Continuo, Reentrenamiento y Gobernanza",
    subtitle=(
        "Estrategia de ingeniería para vigilar la estabilidad del modelo en planta CNC, "
        "definir umbrales de reentrenamiento y garantizar un uso ético y confiable."
    ),
    tags=["Data & Concept Drift", "Umbrales PSI / Recall", "Human-in-the-Loop"],
)

render_crisp_stepper(active_phase=6)

# 1. Cambios en los datos
st.subheader("1. Cambios posibles en planta con el tiempo")
col1, col2 = st.columns(2)
with col1:
    st.markdown(
        """
        <div class="info-card">
            <h4>📉 Data Drift (Deriva de Datos)</h4>
            <ul>
                <li><strong>Variaciones ambientales:</strong> cambios estacionales que modifican <code>Air temperature [K]</code> y la disipación térmica.</li>
                <li><strong>Mezcla de producción:</strong> variación en la proporción histórica de lotes <code>L</code> (60 %), <code>M</code> (30 %) y <code>H</code> (10 %).</li>
                <li><strong>Descalibración de sensores:</strong> deriva gradual en galgas de torque, tacómetros o termopares CNC.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        """
        <div class="info-card">
            <h4>🔄 Concept Drift (Deriva del Concepto)</h4>
            <ul>
                <li><strong>Nuevos materiales o fresas:</strong> aleaciones o insertos distintos modifican el umbral crítico de <code>Tool wear [min]</code>.</li>
                <li><strong>Mantenimiento mayor:</strong> tras cambiar rodamientos o husillo, los límites históricos de vibración y torque cambian.</li>
                <li><strong>Modos de falla inéditos:</strong> averías mecánicas no presentes en los 10.000 ciclos iniciales.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 2. Indicadores y criterios de reentrenamiento
st.subheader("2. Indicadores monitoreados y disparadores de reentrenamiento")
tab_ind, tab_trig, tab_etica = st.tabs(
    ["📊 Indicadores de monitoreo", "🔁 Criterios de reentrenamiento", "⚖️ Ética y confiabilidad"]
)

with tab_ind:
    indicadores_df = pd.DataFrame(
        [
            {"Dimensión": "Desempeño", "Indicador": "Recall en fallas confirmadas (clase 1)", "Frecuencia": "Mensual", "Objetivo": "Evitar fallas no detectadas ni paradas críticas."},
            {"Dimensión": "Desempeño", "Indicador": "Falsos Negativos vs Falsos Positivos", "Frecuencia": "Mensual", "Objetivo": "Equilibrar seguridad operativa y costo de inspecciones."},
            {"Dimensión": "Estabilidad de entradas", "Indicador": "PSI y prueba KS en sensores CNC", "Frecuencia": "Semanal", "Objetivo": "Detectar deriva en Torque, RPM, Temperatura o Tool wear."},
            {"Dimensión": "Estabilidad de salidas", "Indicador": "Distribución de riesgo estimado (%)", "Frecuencia": "Semanal", "Objetivo": "Identificar desplazamientos anómalos en alertas."},
            {"Dimensión": "Calidad de datos", "Indicador": "Nulos, rangos fuera de especificación y latencia", "Frecuencia": "Tiempo real", "Objetivo": "Asegurar lecturas válidas antes de inferir."},
        ]
    )
    st.dataframe(indicadores_df, use_container_width=True, hide_index=True)

with tab_trig:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="info-card">
                <h4>🚨 Por Desempeño</h4>
                <p style="margin-bottom:0;">Reentrenar si el <strong>Recall cae más de 5 puntos porcentuales</strong> respecto a la línea base o suben los falsos negativos críticos.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h4>📊 Por Data Drift</h4>
                <p style="margin-bottom:0;">Revisar y reentrenar si el <strong>PSI supera 0.20</strong> en dos o más sensores clave durante dos semanas seguidas.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="info-card">
                <h4>🗓️ Calendarizado</h4>
                <p style="margin-bottom:0;">Auditoría formal cada <strong>3 a 6 meses</strong> o tras cambios físicos en fresadora, herramienta o proveedor de material.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_etica:
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.warning(
            """
            **Riesgos éticos y usos incorrectos**
            - **Automatización ciega:** confiar sin inspección humana ante un falso negativo puede comprometer la seguridad física.
            - **Uso punitivo:** utilizar alertas mecánicas para sancionar operarios en lugar de diagnosticar desgaste del equipo.
            - **Sesgo entre líneas:** descuidar lotes minoritarios tipo `H` (~10 %) frente a lotes `L` (~60 %).
            """
        )
    with col_e2:
        st.success(
            """
            **Medidas de confiabilidad en planta**
            - **Human-in-the-Loop:** la decisión final de parada o intervención recae siempre en el técnico de mantenimiento.
            - **Versionado y Rollback:** conservar trazabilidad entre dataset, código, parámetros y artefacto `.pkl`.
            - **Quality Gate previo:** todo nuevo modelo debe superar al vigente en Recall y F1 antes de pasar a producción.
            """
        )

render_crisp_q(
    "Fase 6 · Monitoreo y Mantenimiento",
    "Se verificó la definición de métricas operativas post-despliegue (Recall, F1 y deriva PSI/KS), umbrales explícitos de reentrenamiento y salvaguardas éticas con supervisión humana obligatoria.",
)
