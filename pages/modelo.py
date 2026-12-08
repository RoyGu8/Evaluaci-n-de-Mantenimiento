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
    title="Modelo de Machine Learning: Random Forest Classifier",
    subtitle=(
        "Arquitectura del ensamble de 300 árboles de decisión, manejo del desbalance de clases "
        "y validación cruzada estratificada sobre el conjunto de entrenamiento."
    ),
    tags=["Aprendizaje Supervisado", "300 Árboles", "class_weight='balanced'"],
)

render_crisp_stepper(active_phase=3)

if not RESULTS_PATH.exists():
    st.error("No se encontró `assets/resultados_modelo.json`. Ejecuta `entrenamiento.py` primero.")
    st.stop()

res = load_results()
params = res["model_params"]
cv_comp = res["cv_comparison"]

# 1. Diagrama visual de cómo aprende el modelo
st.subheader("1. Cómo funciona el ensamble Random Forest")
st.markdown(
    """
    <div class="arch-flow">
        <div class="arch-node">
            <div class="arch-node-step">Paso 1 · Muestreo</div>
            <div class="arch-node-title">Bootstrap Aleatorio</div>
            <div class="arch-node-desc">Cada uno de los 300 árboles entrena sobre una muestra distinta de los 8.000 ciclos.</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Paso 2 · Reglas Físicas</div>
            <div class="arch-node-title">Cortes No Lineales</div>
            <div class="arch-node-desc">Aprende fronteras combinadas entre torque, velocidad de husillo, temperaturas y desgaste.</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Paso 3 · Balanceo</div>
            <div class="arch-node-title">Peso a Minoritaria</div>
            <div class="arch-node-desc"><code>class_weight="balanced"</code> penaliza más no detectar fallas (3,39 % del histórico).</div>
        </div>
        <div class="arch-node">
            <div class="arch-node-step">Paso 4 · Consenso</div>
            <div class="arch-node-title">Votación Ponderada</div>
            <div class="arch-node-desc">Los 300 árboles promedian sus probabilidades para estimar el riesgo final de falla.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Justificación y fundamento
col_a, col_b = st.columns(2)
with col_a:
    st.markdown(
        """
        <div class="info-card">
            <h4>🌲 Por qué Random Forest en fresadoras CNC</h4>
            <ul>
                <li><strong>Interacciones físicas no lineales:</strong> detecta combinaciones críticas como potencia (<code>Torque × RPM</code>), diferencial térmico o sobreesfuerzo (<code>Torque × Tool wear</code>).</li>
                <li><strong>Robustez operativa:</strong> resiste valores atípicos de sensores y no requiere normalización previa de unidades físicas.</li>
                <li><strong>Interpretabilidad:</strong> cuantifica qué sensores aportan mayor peso a las decisiones preventivas.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_b:
    st.markdown(
        """
        <div class="info-card">
            <h4>⚖️ Manejo del desbalance de clases</h4>
            <p>
                En mantenimiento industrial, solo el <strong>3,39 %</strong> de los registros son fallas. Un clasificador sin
                ponderación tiende a predecir casi siempre operación normal (Recall de apenas <strong>48,72 %</strong> en CV).
                Al usar <code>class_weight="balanced"</code> y <code>min_samples_leaf=2</code>, el Recall en validación
                cruzada asciende a <strong>74,53 %</strong> con un F1 superior.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 3. Hiperparámetros y Validación Cruzada
st.subheader("2. Hiperparámetros reales y validación cruzada (5-fold en Train)")
tab_params, tab_cv = st.tabs(["⚙️ Parámetros del modelo entrenado", "📊 Comparación Validación Cruzada"])

with tab_params:
    params_rows = [
        {"Parámetro": "n_estimators", "Valor real": str(params["n_estimators"]), "Función": "Cantidad de árboles independientes en el bosque."},
        {"Parámetro": "class_weight", "Valor real": str(params["class_weight"]), "Función": "Pondera inversamente las clases para compensar el 3,39 % de fallas."},
        {"Parámetro": "min_samples_leaf", "Valor real": str(params["min_samples_leaf"]), "Función": "Mínimo de muestras por hoja terminal; controla sobreajuste."},
        {"Parámetro": "random_state", "Valor real": str(params["random_state"]), "Función": "Semilla fija para reproducibilidad exacta."},
        {"Parámetro": "n_jobs", "Valor real": str(params["n_jobs"]), "Función": "Ejecución paralela en los núcleos del procesador."},
    ]
    st.dataframe(pd.DataFrame(params_rows), use_container_width=True, hide_index=True)

with tab_cv:
    cv_df = pd.DataFrame(
        [
            {
                "Configuración (CV 5-fold en 8.000 filas)": "Random Forest sin balanceo (baseline)",
                "Accuracy": f"{cv_comp['baseline_unbalanced']['accuracy']:.2%}",
                "Precision (Falla=1)": f"{cv_comp['baseline_unbalanced']['precision']:.2%}",
                "Recall (Falla=1)": f"{cv_comp['baseline_unbalanced']['recall']:.2%}",
                "F1-score (Falla=1)": f"{cv_comp['baseline_unbalanced']['f1']:.2%}",
            },
            {
                "Configuración (CV 5-fold en 8.000 filas)": "Random Forest balanceado (modelo elegido)",
                "Accuracy": f"{cv_comp['balanced_final']['accuracy']:.2%}",
                "Precision (Falla=1)": f"{cv_comp['balanced_final']['precision']:.2%}",
                "Recall (Falla=1)": f"{cv_comp['balanced_final']['recall']:.2%}",
                "F1-score (Falla=1)": f"{cv_comp['balanced_final']['f1']:.2%}",
            },
        ]
    )
    st.dataframe(cv_df, use_container_width=True, hide_index=True)
    st.caption("Validación cruzada ejecutada exclusivamente sobre el 80 % de entrenamiento para evitar contaminación del conjunto de prueba.")

render_crisp_q(
    "Fase 3 · Modelado",
    "Se verificó mediante validación cruzada estratificada (5 folds en entrenamiento) que el ajuste para desbalance de clases (class_weight='balanced', min_samples_leaf=2) incrementó sustancialmente el Recall de fallas frente al modelo base sin fuga hacia el conjunto de prueba.",
)
