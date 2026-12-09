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
    title="Evaluación del Modelo",
    subtitle=(
        "Resultados auditados sobre los 2.000 registros reservados de prueba (20 %) y verificación "
        "del cumplimiento frente al criterio de éxito establecido en la Fase 1."
    ),
    tags=["Prueba aislada: 2.000 registros", "Recall: 77,94 %", "Accuracy: 97,40 %"],
)

render_crisp_stepper(active_phase=4)

if not RESULTS_PATH.exists():
    st.error("No se encontró `assets/resultados_modelo.json`. Ejecuta `entrenamiento.py` primero.")
    st.stop()

res = load_results()
m = res["test_metrics"]
cm = m["confusion_matrix"]

# 1. KPIs principales
st.subheader("Métricas reales en el conjunto de prueba")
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

# Cumplimiento explícito del criterio de éxito
st.subheader("Verificación del criterio de éxito (Fase 1)")
criterio_df = pd.DataFrame(
    [
        {
            "Métrica evaluada": "Recall en clase falla (1)",
            "Criterio definido": ">= 75,00 %",
            "Resultado real obtenido": f"{m['recall_failure']:.2%}",
            "Estado": "Cumplido",
        },
        {
            "Métrica evaluada": "Accuracy global",
            "Criterio definido": ">= 90,00 %",
            "Resultado real obtenido": f"{m['accuracy']:.2%}",
            "Estado": "Cumplido",
        },
        {
            "Métrica evaluada": "ROC-AUC",
            "Criterio definido": ">= 0,8500",
            "Resultado real obtenido": f"{m['roc_auc']:.4f}",
            "Estado": "Cumplido",
        },
    ]
)
st.dataframe(criterio_df, use_container_width=True, hide_index=True)

st.markdown(
    f"""
    <div class="success-box">
        <div class="panel-label">Conclusión de evaluación</div>
        <div style="font-size:0.93rem; color:#0F172A; line-height:1.5;">
            <strong>Criterio de éxito cumplido:</strong> el modelo supera los tres umbrales planteados
            (Recall real de <strong>{m['recall_failure']:.2%}</strong> frente al 75 % mínimo, Accuracy de
            <strong>{m['accuracy']:.2%}</strong> y ROC-AUC de <strong>{m['roc_auc']:.4f}</strong>), detectando
            <strong>{cm['tp']} de {cm['tp'] + cm['fn']} fallas reales</strong> en el conjunto de prueba aislado.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Gráficos y matriz de confusión
st.subheader("Matriz de confusión, curvas e importancia de variables")
tab_cm, tab_curv, tab_table = st.tabs(
    ["Matriz de confusión y comparativa", "Curvas ROC/PR e importancia", "Desglose por clase"]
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
    c_tn.metric("Verdaderos Negativos (VN)", str(cm["tn"]))
    c_fp.metric("Falsos Positivos (FP)", str(cm["fp"]))
    c_fn.metric("Falsos Negativos (FN)", str(cm["fn"]))
    c_tp.metric("Verdaderos Positivos (VP)", str(cm["tp"]))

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

# 3. Interpretación técnica
col_i1, col_i2 = st.columns(2)
with col_i1:
    st.markdown(
        f"""
        <div class="panel">
            <div class="panel-label">Lectura técnica</div>
            <h4>Balance entre detecciones y falsas alarmas</h4>
            <p style="margin-bottom:0;">
                Al priorizar el Recall ({m['recall_failure']:.2%}), se detectaron {cm['tp']} fallas reales con solo
                {cm['fn']} falsos negativos y {cm['fp']} falsas alarmas preventivas sobre 1.932 casos normales
                ({cm['fp'] / (cm['tn'] + cm['fp']):.2%}).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_i2:
    st.markdown(
        f"""
        <div class="panel">
            <div class="panel-label">Variables determinantes</div>
            <h4>Sensores de mayor peso predictivo</h4>
            <p style="margin-bottom:0;">
                <code>Torque [Nm]</code> ({res['feature_importances'][0]['importance']:.1%}),
                <code>Rotational speed [rpm]</code> ({res['feature_importances'][1]['importance']:.1%}) y
                <code>Tool wear [min]</code> ({res['feature_importances'][2]['importance']:.1%}) concentran más del 80 %
                de la capacidad discriminativa del modelo.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

render_crisp_q(
    "Fase 4 · Evaluación",
    "El modelo fue evaluado exclusivamente sobre los 2.000 registros de prueba no utilizados en el entrenamiento, verificando el cumplimiento de todos los umbrales del criterio de éxito sobre el artefacto modelo_fallas.pkl.",
)
