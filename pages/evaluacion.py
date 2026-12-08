"""Página 5: Evaluación real del modelo sobre el conjunto de prueba (20 %)."""

import pandas as pd
import streamlit as st

from utils import (
    ASSETS_DIR,
    RESULTS_PATH,
    inject_custom_css,
    load_results,
    render_crisp_q,
    render_crisp_stepper,
    render_hero,
)

inject_custom_css()

render_hero(
    badge="CRISP-ML(Q) · Fase 4 · Evaluación",
    title="Evaluación Real del Modelo en Prueba",
    subtitle=(
        "Resultados auditados sobre los 2.000 registros reservados de prueba (20 %), "
        "con foco prioritario en el Recall para no omitir fallas mecánicas reales."
    ),
    tags=["2.000 Registros de Prueba", "Recall: 77,94 %", "ROC-AUC: 0,9620"],
)

render_crisp_stepper(active_phase=4)

if not RESULTS_PATH.exists():
    st.error("No se encontró `assets/resultados_modelo.json`. Ejecuta `entrenamiento.py` primero.")
    st.stop()

res = load_results()
m = res["test_metrics"]
cm = m["confusion_matrix"]

# 1. KPIs principales
st.subheader("1. Métricas reales obtenidas en prueba")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Accuracy global", f"{m['accuracy']:.2%}")
k2.metric("Precision (Falla = 1)", f"{m['precision_failure']:.2%}")
k3.metric("Recall (Falla = 1)", f"{m['recall_failure']:.2%}")
k4.metric("F1-score (Falla = 1)", f"{m['f1_failure']:.2%}")

k5, k6, k7, k8 = st.columns(4)
k5.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
k6.metric("PR-AUC", f"{m['pr_auc']:.4f}")
k7.metric("Macro F1-score", f"{m['macro_f1']:.2%}")
k8.metric("Weighted F1-score", f"{m['weighted_f1']:.2%}")

# 2. Gráficos y matriz de confusión en pestañas limpias
st.subheader("2. Matriz de confusión, curvas e importancia de variables")
tab_cm, tab_curv, tab_table = st.tabs(
    ["🟦 Matriz de confusión y métricas", "📈 Curvas ROC/PR e importancia", "📋 Desglose por clase"]
)

with tab_cm:
    col_cm, col_met = st.columns([1, 1.3])
    with col_cm:
        cm_img = ASSETS_DIR / "matriz_confusion.png"
        if cm_img.exists():
            st.image(str(cm_img), caption="Matriz de confusión real (2.000 registros de prueba).", use_container_width=True)
    with col_met:
        met_img = ASSETS_DIR / "metricas_evaluacion.png"
        if met_img.exists():
            st.image(str(met_img), caption="Impacto del balanceo en CV y métricas reales en prueba.", use_container_width=True)

    c_tn, c_fp, c_fn, c_tp = st.columns(4)
    c_tn.info(f"**Verdaderos Negativos (VN):** {cm['tn']}\n\nCiclos estables clasificados correctamente.")
    c_fp.warning(f"**Falsos Positivos (FP):** {cm['fp']}\n\nInspecciones preventivas sin falla real.")
    c_fn.error(f"**Falsos Negativos (FN):** {cm['fn']}\n\nFallas reales no anticipadas.")
    c_tp.success(f"**Verdaderos Positivos (VP):** {cm['tp']}\n\nFallas reales detectadas a tiempo.")

with tab_curv:
    col_curv, col_imp = st.columns(2)
    with col_curv:
        curv_img = ASSETS_DIR / "curvas_roc_pr.png"
        if curv_img.exists():
            st.image(str(curv_img), caption="Capacidad discriminativa ROC-AUC y PR-AUC.", use_container_width=True)
    with col_imp:
        imp_img = ASSETS_DIR / "importancia_variables.png"
        if imp_img.exists():
            st.image(str(imp_img), caption="Importancia relativa de las variables en el bosque.", use_container_width=True)

with tab_table:
    class_table = pd.DataFrame(
        [
            {
                "Clase": "0 · Operación normal",
                "Soporte (Prueba)": cm["tn"] + cm["fp"],
                "Precision": f"{m['precision_normal']:.2%}",
                "Recall": f"{m['recall_normal']:.2%}",
                "F1-score": f"{m['f1_normal']:.2%}",
            },
            {
                "Clase": "1 · Falla mecánica",
                "Soporte (Prueba)": cm["tp"] + cm["fn"],
                "Precision": f"{m['precision_failure']:.2%}",
                "Recall": f"{m['recall_failure']:.2%}",
                "F1-score": f"{m['f1_failure']:.2%}",
            },
        ]
    )
    st.dataframe(class_table, use_container_width=True, hide_index=True)

# 3. Interpretación y conclusión
st.subheader("3. Interpretación y conclusión de rendimiento")
col_i1, col_i2 = st.columns(2)
with col_i1:
    st.markdown(
        f"""
        <div class="info-card">
            <h4>🔎 Lectura técnica de los resultados</h4>
            <ul>
                <li><strong>Detección de fallas (Recall = {m['recall_failure']:.2%}):</strong> de las {cm['tp'] + cm['fn']} fallas reales en prueba, el modelo detectó <strong>{cm['tp']}</strong> y omitió {cm['fn']}.</li>
                <li><strong>Costo controlado de falsas alarmas:</strong> solo {cm['fp']} alertas preventivas sobre 1.932 operaciones normales ({cm['fp'] / (cm['tn'] + cm['fp']):.2%}).</li>
                <li><strong>Variables dominantes:</strong> <code>Torque [Nm]</code> ({res['feature_importances'][0]['importance']:.1%}), <code>Rotational speed [rpm]</code> ({res['feature_importances'][1]['importance']:.1%}) y <code>Tool wear [min]</code> ({res['feature_importances'][2]['importance']:.1%}).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_i2:
    st.markdown(
        f"""
        <div class="info-card">
            <h4>🏁 Conclusión para mantenimiento preventivo</h4>
            <p>
                Con una exactitud global de <strong>{m['accuracy']:.2%}</strong>, un <strong>ROC-AUC de {m['roc_auc']:.4f}</strong>
                y un <strong>PR-AUC de {m['pr_auc']:.4f}</strong> sin usar variables de diagnóstico posterior, el modelo ofrece
                un balance sólido para apoyar decisiones de inspección preventiva: una revisión anticipada es mucho menos
                costosa que una parada imprevista de fresadora CNC.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

render_crisp_q(
    "Fase 4 · Evaluación",
    "Se verificó que todas las métricas reportadas (Accuracy 97,40 %, Precision 58,89 %, Recall 77,94 %, F1 67,09 % y matriz de confusión) provienen exclusivamente del conjunto de prueba aislado (2.000 registros) evaluado sobre el artefacto modelo_fallas.pkl.",
)
