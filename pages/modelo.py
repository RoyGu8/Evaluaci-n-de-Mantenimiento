"""Página 4: Explicación del algoritmo Random Forest Classifier y proceso de entrenamiento."""

import pandas as pd
import streamlit as st

from utils import (
    RESULTS_PATH,
    inject_custom_css,
    load_results,
    render_crisp_q,
    render_crisp_stepper,
    render_hero,
)

inject_custom_css()

render_hero(
    badge="CRISP-ML(Q) · Fase 3 · Modelado",
    title="Modelo de Machine Learning",
    subtitle=(
        "Arquitectura del clasificador Random Forest integrado en Pipeline de Scikit-learn, "
        "ajuste por desbalance de clases y validación cruzada sobre entrenamiento."
    ),
    tags=["RandomForestClassifier", "300 árboles", "class_weight='balanced'"],
)

render_crisp_stepper(active_phase=3)

if not RESULTS_PATH.exists():
    st.error("No se encontró `assets/resultados_modelo.json`. Ejecuta `entrenamiento.py` primero.")
    st.stop()

res = load_results()
params = res["model_params"]
cv_comp = res["cv_comparison"]

# 1. Flujo de aprendizaje
st.subheader("Funcionamiento del ensamble Random Forest")
st.markdown(
    """
    <div class="arch-flow">
        <div class="arch-node">
            <div class="arch-node-step">Paso 01 · Muestreo</div>
            <div class="arch-node-title">Bootstrap</div>
            <div class="arch-node-desc">Cada uno de los 300 árboles entrena sobre una muestra distinta de los 8.000 ciclos.</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Paso 02 · Cortes</div>
            <div class="arch-node-title">Reglas no lineales</div>
            <div class="arch-node-desc">Aprende fronteras combinadas entre torque, RPM, diferencial térmico y desgaste.</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Paso 03 · Ponderación</div>
            <div class="arch-node-title">Ajuste de desbalance</div>
            <div class="arch-node-desc"><code>class_weight="balanced"</code> compensa la baja frecuencia de fallas (3,39 %).</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Paso 04 · Salida</div>
            <div class="arch-node-title">Votación promedio</div>
            <div class="arch-node-desc">Promedia las probabilidades de los 300 árboles para estimar el riesgo de falla.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Justificación y desbalance
col_a, col_b = st.columns(2)
with col_a:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-label">Justificación técnica</div>
            <h4>Por qué Random Forest se ajusta al problema</h4>
            <ul style="margin-bottom:0;">
                <li><strong>Interacciones físicas no lineales:</strong> captura relaciones entre potencia (<code>Torque × RPM</code>), gradiente térmico y sobreesfuerzo (<code>Torque × Tool wear</code>).</li>
                <li><strong>Estabilidad frente a ruido:</strong> reduce la varianza respecto a un árbol individual y tolera lecturas extremas en sensores.</li>
                <li><strong>Integración directa en Pipeline:</strong> encapsula preprocesamiento y clasificación en un único artefacto <code>.pkl</code>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_b:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-label">Manejo del desbalance</div>
            <h4>Impacto en la detección de fallas</h4>
            <p style="margin-bottom:0;">
                Como solo el <strong>3,39 %</strong> del histórico corresponde a fallas, un modelo sin ponderación omite más
                de la mitad de las averías (Recall de <strong>48,72 %</strong> en validación cruzada). Configurar
                <code>class_weight="balanced"</code> y <code>min_samples_leaf=2</code> eleva el Recall promedio en validación
                cruzada a <strong>74,53 %</strong> y mejora el F1-score de la clase minoritaria.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 3. Hiperparámetros y Validación Cruzada
st.subheader("Configuración del modelo y validación cruzada")
tab_params, tab_cv = st.tabs(["Parámetros utilizados", "Comparación en Validación Cruzada (5-fold)"])

with tab_params:
    params_rows = [
        {"Parámetro": "n_estimators", "Valor real": str(params["n_estimators"]), "Función": "Cantidad de árboles de decisión independientes en el ensamble."},
        {"Parámetro": "class_weight", "Valor real": str(params["class_weight"]), "Función": "Pondera inversamente las clases para compensar el desbalance (96,61 % vs 3,39 %)."},
        {"Parámetro": "min_samples_leaf", "Valor real": str(params["min_samples_leaf"]), "Función": "Mínimo de observaciones por hoja terminal para controlar sobreajuste."},
        {"Parámetro": "random_state", "Valor real": str(params["random_state"]), "Función": "Semilla fija para garantizar reproducibilidad exacta del entrenamiento."},
        {"Parámetro": "n_jobs", "Valor real": str(params["n_jobs"]), "Función": "Entrenamiento paralelo utilizando todos los núcleos disponibles."},
    ]
    st.dataframe(pd.DataFrame(params_rows), use_container_width=True, hide_index=True)

with tab_cv:
    cv_df = pd.DataFrame(
        [
            {
                "Configuración (5-fold en 8.000 filas)": "Random Forest sin balanceo (baseline)",
                "Accuracy": f"{cv_comp['baseline_unbalanced']['accuracy']:.2%}",
                "Precision (Falla=1)": f"{cv_comp['baseline_unbalanced']['precision']:.2%}",
                "Recall (Falla=1)": f"{cv_comp['baseline_unbalanced']['recall']:.2%}",
                "F1-score (Falla=1)": f"{cv_comp['baseline_unbalanced']['f1']:.2%}",
            },
            {
                "Configuración (5-fold en 8.000 filas)": "Random Forest balanceado (seleccionado)",
                "Accuracy": f"{cv_comp['balanced_final']['accuracy']:.2%}",
                "Precision (Falla=1)": f"{cv_comp['balanced_final']['precision']:.2%}",
                "Recall (Falla=1)": f"{cv_comp['balanced_final']['recall']:.2%}",
                "F1-score (Falla=1)": f"{cv_comp['balanced_final']['f1']:.2%}",
            },
        ]
    )
    st.dataframe(cv_df, use_container_width=True, hide_index=True)
    st.caption("La validación cruzada estratificada se ejecutó únicamente sobre el 80 % de entrenamiento sin tocar el conjunto de prueba.")

render_crisp_q(
    "Fase 3 · Modelado",
    "Se fijó la semilla aleatoria (random_state=42) en la partición y en el clasificador Random Forest para garantizar reproducibilidad exacta, validando mediante 5-fold CV en entrenamiento la mejora de Recall frente al modelo base.",
)
