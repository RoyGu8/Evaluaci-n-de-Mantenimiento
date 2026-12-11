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
    title="Monitoreo y Gobernanza del Modelo",
    subtitle=(
        "Vigilancia operativa de deriva de datos, indicadores con umbral de reentrenamiento "
        "y gestión de riesgos éticos o de uso indebido en planta industrial."
    ),
    tags=["Data & Concept Drift", "Umbral PSI > 0,20 / Recall -5 pp", "Supervisión humana"],
)

render_crisp_stepper(active_phase=6)

# 1. Cambios en los datos
st.subheader("Cambios esperados en los datos con el tiempo")
col1, col2 = st.columns(2)
with col1:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-label">Data Drift</div>
            <h4>Cambios en la distribución de entradas</h4>
            <ul style="margin-bottom:0;">
                <li><strong>Temperatura estacional:</strong> desplazamientos en <code>Air temperature [K]</code> que modifican la disipación térmica.</li>
                <li><strong>Mezcla de producción:</strong> variación en el reparto histórico de lotes <code>L</code> (60 %), <code>M</code> (30 %) y <code>H</code> (10 %).</li>
                <li><strong>Descalibración de sensores:</strong> deriva gradual en galgas de torque, tacómetros o termopares industriales.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-label">Concept Drift</div>
            <h4>Cambios en la relación operación-falla</h4>
            <ul style="margin-bottom:0;">
                <li><strong>Nuevos materiales o herramientas:</strong> insertos o componentes distintos alteran el umbral crítico de <code>Tool wear [min]</code>.</li>
                <li><strong>Mantenimiento mayor:</strong> reemplazo de rodamientos o ejes cambia los límites seguros de torque y RPM.</li>
                <li><strong>Nuevos modos de falla:</strong> averías no representadas en los 10.000 ciclos iniciales.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 2. Indicadores, reentrenamiento y ética
st.subheader("Indicadores, criterios de reentrenamiento y ética")
tab_ind, tab_trig, tab_etica = st.tabs(
    ["Indicadores monitoreados", "Señal de reentrenamiento", "Riesgos éticos y confiabilidad"]
)

with tab_ind:
    indicadores_df = pd.DataFrame(
        [
            {"Dimensión": "Desempeño", "Indicador": "Recall en fallas confirmadas (clase 1)", "Frecuencia": "Mensual", "Objetivo": "Evitar fallas no detectadas ni paradas críticas."},
            {"Dimensión": "Desempeño", "Indicador": "Falsos Negativos vs Falsos Positivos", "Frecuencia": "Mensual", "Objetivo": "Equilibrar seguridad operativa y costo de inspecciones."},
            {"Dimensión": "Estabilidad de entradas", "Indicador": "PSI y prueba KS en sensores operativos", "Frecuencia": "Semanal", "Objetivo": "Detectar deriva en Torque, RPM, Temperatura o Tool wear."},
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
            <div class="panel" style="height:100%;">
                <div class="panel-label">Disparador 01</div>
                <h4>Caída de Recall</h4>
                <p style="margin-bottom:0;">Reentrenar si el <strong>Recall cae más de 5 puntos porcentuales</strong> respecto a la evaluación base (77,94 %) o aumentan los falsos negativos.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="panel" style="height:100%;">
                <div class="panel-label">Disparador 02</div>
                <h4>Deriva estadística (PSI)</h4>
                <p style="margin-bottom:0;">Reentrenar si el <strong>PSI supera 0,20</strong> en dos o más variables clave durante dos semanas consecutivas.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="panel" style="height:100%;">
                <div class="panel-label">Disparador 03</div>
                <h4>Revisión programada</h4>
                <p style="margin-bottom:0;">Auditoría formal cada <strong>3 a 6 meses</strong> o tras cambios físicos en equipos, herramientas o aleaciones.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_etica:
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-label">Riesgos éticos y mal uso</div>
                <h4>Limitaciones operativas a vigilar</h4>
                <ul style="margin-bottom:0;">
                    <li><strong>Automatización ciega:</strong> omitir la inspección física confiando en un único puntaje pone en riesgo la seguridad del operario.</li>
                    <li><strong>Uso punitivo:</strong> emplear alertas mecánicas para sancionar trabajadores en lugar de atender el desgaste del equipo.</li>
                    <li><strong>Sesgo por volumen:</strong> desatender lotes minoritarios tipo <code>H</code> (~10 %) frente a lotes <code>L</code> (~60 %).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_e2:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-label">Confiabilidad del sistema</div>
                <h4>Controles de ingeniería en planta</h4>
                <ul style="margin-bottom:0;">
                    <li><strong>Human-in-the-Loop:</strong> el técnico de mantenimiento valida la alerta antes de detener o intervenir la máquina.</li>
                    <li><strong>Versionado y rollback:</strong> trazabilidad entre dataset, código y artefacto <code>.pkl</code>.</li>
                    <li><strong>Quality Gate:</strong> ningún reentrenamiento pasa a producción sin superar al modelo vigente en Recall y F1.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

render_crisp_q(
    "Fase 6 · Monitoreo y Mantenimiento",
    "Se definió el Recall operativo y el índice PSI como indicadores principales de vigilancia junto con sus umbrales de reentrenamiento (caída > 5 pp en Recall o PSI > 0,20) y la supervisión humana obligatoria.",
)
