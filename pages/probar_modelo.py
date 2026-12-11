"""Página 6: Evaluación del estado operativo de la maquinaria y recomendación de mantenimiento preventivo."""

import math

import pandas as pd
import streamlit as st

from utils import (
    MODEL_PATH,
    PRODUCT_TYPES,
    RESULTS_PATH,
    build_prediction_input,
    inject_custom_css,
    load_model,
    load_results,
    render_crisp_q,
    render_crisp_stepper,
    render_hero,
)

inject_custom_css()

render_hero(
    badge="CRISP-ML(Q) · Fase 5 · Despliegue Operativo",
    title="Evaluación del estado operativo de la maquinaria",
    subtitle=(
        "Introduce los parámetros de operación de una máquina industrial o carga uno de los registros reales "
        "de AI4I 2020 para estimar el riesgo de falla y obtener la recomendación de mantenimiento preventivo."
    ),
    tags=["Modelo: modelo_fallas.pkl", "6 variables físicas", "3 niveles de riesgo"],
)

render_crisp_stepper(active_phase=5)

if not MODEL_PATH.exists() or not RESULTS_PATH.exists():
    st.error("No se encontró `modelo_fallas.pkl` o `assets/resultados_modelo.json`. Ejecuta `entrenamiento.py` primero.")
    st.stop()

model = load_model()
res = load_results()
verified_cases = res["verified_test_cases"]

# Inicializar estado del formulario con el primer caso real
default_inputs = verified_cases[0]["inputs"]
STATE_DEFAULTS = {
    "input_type": default_inputs["Type"],
    "input_air_temp": float(default_inputs["Air temperature [K]"]),
    "input_proc_temp": float(default_inputs["Process temperature [K]"]),
    "input_rpm": int(default_inputs["Rotational speed [rpm]"]),
    "input_torque": float(default_inputs["Torque [Nm]"]),
    "input_wear": int(default_inputs["Tool wear [min]"]),
    "active_case_info": None,
}
for k, v in STATE_DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_preset_case(case: dict) -> None:
    """Carga los valores reales de un registro histórico del dataset en el formulario."""
    inp = case["inputs"]
    st.session_state["input_type"] = inp["Type"]
    st.session_state["input_air_temp"] = float(inp["Air temperature [K]"])
    st.session_state["input_proc_temp"] = float(inp["Process temperature [K]"])
    st.session_state["input_rpm"] = int(inp["Rotational speed [rpm]"])
    st.session_state["input_torque"] = float(inp["Torque [Nm]"])
    st.session_state["input_wear"] = int(inp["Tool wear [min]"])
    st.session_state["active_case_info"] = case


def classify_maintenance_risk(risk_score: float) -> dict[str, str]:
    """Traduce el riesgo estimado de falla del modelo a un nivel de decisión de mantenimiento.

    No altera la salida del modelo; agrupa el puntaje continuo estimado en tres bandas
    operativas claras para apoyar la planificación de inspecciones.
    """
    if risk_score >= 0.70:
        return {
            "level": "Riesgo elevado",
            "panel_class": "high",
            "accent_color": "#B91C1C",
            "title_color": "#991B1B",
            "action": "Se recomienda programar una inspección técnica y mantenimiento preventivo.",
            "meaning": (
                "Las condiciones actuales presentan una alta similitud con registros históricos que derivaron en falla mecánica. "
                "Postergar la revisión aumenta la probabilidad de una parada no planificada o daño en componentes."
            ),
            "steps": (
                "Priorizar orden de mantenimiento preventivo antes del siguiente turno, revisar desgaste físico de herramienta, "
                "verificar sistema de disipación térmica y validar estabilidad de torque y velocidad."
            ),
        }
    if risk_score >= 0.30:
        return {
            "level": "Riesgo moderado",
            "panel_class": "mod",
            "accent_color": "#B45309",
            "title_color": "#92400E",
            "action": "Se recomienda revisar las condiciones operativas y planificar una inspección.",
            "meaning": (
                "El equipo muestra señales intermedias de exigencia térmica o mecánica respecto al histórico normal. "
                "Aunque no necesariamente implica una falla inmediata, conviene verificar parámetros antes de que escale."
            ),
            "steps": (
                "Ajustar o auditar parámetros de operación (diferencial térmico, carga de torque y desgaste acumulado) "
                "y agendar una inspección preventiva en la próxima ventana programada."
            ),
        }
    return {
        "level": "Riesgo bajo",
        "panel_class": "low",
        "accent_color": "#047857",
        "title_color": "#065F46",
        "action": "No se identifica una señal elevada de falla; continuar con el mantenimiento preventivo programado.",
        "meaning": (
            "Los valores ingresados se ubican dentro de patrones operativos históricamente estables. "
            "No se justifica una intervención correctiva anticipada por fuera del plan regular."
        ),
        "steps": (
            "Mantener la rutina estándar de monitoreo de sensores y respetar el calendario habitual de inspección "
            "y recambio de herramientas."
        ),
    }


def build_risk_gauge_svg(risk_score: float, risk_info: dict[str, str]) -> str:
    """Genera un indicador gráfico semicircular SVG del riesgo estimado (0 % a 100 %)."""
    pct = min(max(risk_score, 0.0), 1.0)
    angle_deg = 180.0 * (1.0 - pct)
    angle_rad = math.radians(angle_deg)
    cx, cy, r = 130.0, 122.0, 92.0
    nx = cx + (r - 12.0) * math.cos(angle_rad)
    ny = cy - (r - 12.0) * math.sin(angle_rad)
    accent = risk_info["accent_color"]

    def arc_point(deg: float) -> tuple[float, float]:
        rad = math.radians(deg)
        return cx + r * math.cos(rad), cy - r * math.sin(rad)

    p0 = arc_point(180)
    p30 = arc_point(126)
    p70 = arc_point(54)
    p100 = arc_point(0)

    return f"""
    <div style="background:#FFFFFF; border:1px solid #DCE3EC; border-radius:8px; padding:1rem 1.1rem; text-align:center;">
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:#64748B; margin-bottom:0.25rem;">
            Indicador de Riesgo
        </div>
        <svg viewBox="0 0 260 155" style="width:100%; max-width:255px; height:auto; display:block; margin:0 auto;">
            <path d="M {p0[0]:.1f} {p0[1]:.1f} A {r} {r} 0 0 1 {p30[0]:.1f} {p30[1]:.1f}" fill="none" stroke="#10B981" stroke-width="16" stroke-linecap="butt"/>
            <path d="M {p30[0]:.1f} {p30[1]:.1f} A {r} {r} 0 0 1 {p70[0]:.1f} {p70[1]:.1f}" fill="none" stroke="#F59E0B" stroke-width="16" stroke-linecap="butt"/>
            <path d="M {p70[0]:.1f} {p70[1]:.1f} A {r} {r} 0 0 1 {p100[0]:.1f} {p100[1]:.1f}" fill="none" stroke="#EF4444" stroke-width="16" stroke-linecap="butt"/>
            <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#0F1E36" stroke-width="3.5" stroke-linecap="round"/>
            <circle cx="{cx}" cy="{cy}" r="6.5" fill="{accent}" stroke="#FFFFFF" stroke-width="2"/>
            <text x="30" y="140" font-size="10" fill="#64748B" font-weight="600">0%</text>
            <text x="122" y="18" font-size="10" fill="#64748B" font-weight="600">50%</text>
            <text x="218" y="140" font-size="10" fill="#64748B" font-weight="600">100%</text>
        </svg>
        <div style="font-family:'JetBrains Mono',monospace; font-size:1.72rem; font-weight:700; color:{accent}; line-height:1.1; margin-top:-0.2rem;">
            {pct:.2%}
        </div>
        <div style="font-size:0.84rem; font-weight:650; color:#0F1E36; margin-top:0.2rem;">
            {risk_info['level']}
        </div>
    </div>
    """


# 1. Tres registros reales de prueba
st.subheader("Registros de prueba precargados")
st.caption(
    "Selecciona un registro real del conjunto de prueba para cargar sus parámetros operativos y luego presiona "
    "**\"EVALUAR NECESIDAD DE MANTENIMIENTO\"**."
)

preset_meta = [
    ("Operación estable", "tag-low", "Riesgo bajo", "Condiciones nominales con bajo desgaste acumulado."),
    ("Sobrecarga crítica", "tag-high", "Riesgo elevado", "Alta velocidad de rotación con par motor crítico."),
    ("Alerta térmica", "tag-mod", "Riesgo moderado", "Diferencial térmico estrecho en lote de calidad M."),
]

preset_cols = st.columns(3)
for col, case, (card_title, badge_cls, badge_txt, card_desc) in zip(preset_cols, verified_cases, preset_meta):
    inp = case["inputs"]
    with col:
        st.markdown(
            f"""
            <div class="preset-card">
                <div class="preset-head">
                    <span class="preset-id">UDI {case['udi']} · {case['product_id']}</span>
                    <span class="{badge_cls}">{badge_txt}</span>
                </div>
                <div class="preset-title">{card_title}</div>
                <div class="preset-desc">{card_desc}</div>
                <div class="spec-grid">
                    <div class="spec-item"><div class="spec-label">Tipo</div><div class="spec-val">{inp['Type']}</div></div>
                    <div class="spec-item"><div class="spec-label">T. Aire</div><div class="spec-val">{inp['Air temperature [K]']} K</div></div>
                    <div class="spec-item"><div class="spec-label">T. Proc</div><div class="spec-val">{inp['Process temperature [K]']} K</div></div>
                    <div class="spec-item"><div class="spec-label">Velocidad</div><div class="spec-val">{inp['Rotational speed [rpm]']} rpm</div></div>
                    <div class="spec-item"><div class="spec-label">Torque</div><div class="spec-val">{inp['Torque [Nm]']} Nm</div></div>
                    <div class="spec-item"><div class="spec-label">Desgaste</div><div class="spec-val">{inp['Tool wear [min]']} min</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            f"Cargar {case['product_id']}",
            key=f"btn_preset_{case['udi']}",
            type="secondary",
            use_container_width=True,
            on_click=apply_preset_case,
            args=(case,),
        )

if st.session_state["active_case_info"] is not None:
    loaded_case = st.session_state["active_case_info"]
    st.info(
        f"Registro real **UDI {loaded_case['udi']} ({loaded_case['product_id']})** cargado. "
        "Presiona **\"EVALUAR NECESIDAD DE MANTENIMIENTO\"** para ejecutar la evaluación con el modelo."
    )

# 2. Formulario de evaluación
st.subheader("Evaluación del estado operativo de la maquinaria")

with st.form("maintenance_evaluation_form"):
    col_g1, col_g2, col_g3 = st.columns(3)

    with col_g1:
        st.markdown('<div class="field-group-title">01 · Lote y Ambiente</div>', unsafe_allow_html=True)
        product_type = st.selectbox(
            "Tipo de producto (Type)",
            options=PRODUCT_TYPES,
            key="input_type",
        )
        st.markdown(
            '<div class="param-hint">Variante de calidad del lote procesado: L (baja), M (media) o H (alta).</div>',
            unsafe_allow_html=True,
        )
        air_temp = st.number_input(
            "Temperatura del aire [K]",
            min_value=280.0,
            max_value=330.0,
            step=0.1,
            format="%.1f",
            key="input_air_temp",
        )
        st.markdown(
            '<div class="param-hint">Temperatura ambiental alrededor de la máquina (rango AI4I: 295.3 – 304.5 K).</div>',
            unsafe_allow_html=True,
        )

    with col_g2:
        st.markdown('<div class="field-group-title">02 · Proceso y Rotación</div>', unsafe_allow_html=True)
        process_temp = st.number_input(
            "Temperatura del proceso [K]",
            min_value=290.0,
            max_value=340.0,
            step=0.1,
            format="%.1f",
            key="input_proc_temp",
        )
        st.markdown(
            '<div class="param-hint">Temperatura interna en zona de proceso (rango AI4I: 305.7 – 313.8 K).</div>',
            unsafe_allow_html=True,
        )
        rotational_speed = st.number_input(
            "Velocidad de rotación [rpm]",
            min_value=500,
            max_value=3500,
            step=10,
            key="input_rpm",
        )
        st.markdown(
            '<div class="param-hint">Revoluciones por minuto del eje principal (rango AI4I: 1.168 – 2.886 rpm).</div>',
            unsafe_allow_html=True,
        )

    with col_g3:
        st.markdown('<div class="field-group-title">03 · Carga y Herramienta</div>', unsafe_allow_html=True)
        torque = st.number_input(
            "Torque [Nm]",
            min_value=0.0,
            max_value=120.0,
            step=0.5,
            format="%.1f",
            key="input_torque",
        )
        st.markdown(
            '<div class="param-hint">Esfuerzo de torsión aplicado durante la operación (rango AI4I: 3.8 – 76.6 Nm).</div>',
            unsafe_allow_html=True,
        )
        tool_wear = st.number_input(
            "Desgaste de herramienta [min]",
            min_value=0,
            max_value=300,
            step=1,
            key="input_wear",
        )
        st.markdown(
            '<div class="param-hint">Tiempo acumulado de desgaste en la herramienta (rango AI4I: 0 – 253 min).</div>',
            unsafe_allow_html=True,
        )

    submitted = st.form_submit_button(
        "EVALUAR NECESIDAD DE MANTENIMIENTO",
        type="primary",
        use_container_width=True,
    )

# 3. Resultados de la evaluación (modelo real)
if submitted:
    input_df = build_prediction_input(
        product_type=product_type,
        air_temp=air_temp,
        process_temp=process_temp,
        rotational_speed=rotational_speed,
        torque=torque,
        tool_wear=tool_wear,
    )

    pred_class = int(model.predict(input_df)[0])
    proba_normal, proba_failure = (float(p) for p in model.predict_proba(input_df)[0])
    risk_info = classify_maintenance_risk(proba_failure)

    st.subheader("Resultados de la evaluación")

    col_gauge, col_panel = st.columns([0.9, 1.5])
    with col_gauge:
        st.markdown(build_risk_gauge_svg(proba_failure, risk_info), unsafe_allow_html=True)

    with col_panel:
        st.markdown(
            f"""
            <div class="risk-panel {risk_info['panel_class']}">
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; font-weight:600; text-transform:uppercase; letter-spacing:0.05em; color:{risk_info['title_color']}; margin-bottom:0.3rem;">
                    Salida Random Forest · Clasificación binaria: {"Alerta (1)" if pred_class == 1 else "Normal (0)"}
                </div>
                <h3 style="margin:0 0 0.55rem 0; color:{risk_info['title_color']}; font-size:1.25rem;">
                    {risk_info['level']} — {proba_failure:.2%} de riesgo estimado
                </h3>
                <p style="margin:0 0 0.5rem 0; color:#0F172A; font-size:0.93rem;">
                    <strong>Recomendación:</strong> {risk_info['action']}
                </p>
                <p style="margin:0 0 0.5rem 0; color:#334155; font-size:0.90rem;">
                    <strong>Significado operativo:</strong> {risk_info['meaning']}
                </p>
                <p style="margin:0; color:#334155; font-size:0.90rem;">
                    <strong>Acción técnica sugerida:</strong> {risk_info['steps']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        f"Nota interpretativa: el porcentaje ({proba_failure:.2%}) representa el riesgo estimado de falla según "
        "patrones históricos de AI4I 2020; no constituye una probabilidad exacta de que el mantenimiento sea necesario."
    )

    temp_diff = process_temp - air_temp
    overstrain_proxy = torque * tool_wear
    with st.expander("Sección técnica: estimación histórica y vector enviado al modelo"):
        st.markdown(
            """
            El sistema consulta directamente el pipeline serializado **`modelo_fallas.pkl`** (Random Forest de 300 árboles
            entrenado con **10.000 ciclos reales** de AI4I 2020). Las 6 variables ingresadas se envían en el orden exacto
            del entrenamiento sin modificar las probabilidades calculadas.
            """
        )
        st.dataframe(input_df, use_container_width=True, hide_index=True)
        st.write(
            f"- **Diferencial térmico (Proceso − Aire):** `{temp_diff:.1f} K`\n"
            f"- **Producto Torque × Desgaste:** `{overstrain_proxy:.1f} Nm·min`\n"
            f"- **Complemento de operación estable:** `{proba_normal:.2%}`"
        )

        for case in verified_cases:
            ci = case["inputs"]
            if (
                ci["Type"] == product_type
                and abs(ci["Air temperature [K]"] - air_temp) < 1e-6
                and abs(ci["Process temperature [K]"] - process_temp) < 1e-6
                and int(ci["Rotational speed [rpm]"]) == int(rotational_speed)
                and abs(ci["Torque [Nm]"] - torque) < 1e-6
                and int(ci["Tool wear [min]"]) == int(tool_wear)
            ):
                modes = ", ".join(case["actual_failure_modes"]) if case["actual_failure_modes"] else "Ninguna"
                st.success(
                    f"Registro histórico contrastado (UDI {case['udi']} · {case['product_id']}): "
                    f"etiqueta real = {case['actual_failure']} (diagnóstico histórico: {modes})."
                )
                break

# 4. Sección dedicada: Recomendación de mantenimiento
st.subheader("Recomendación de mantenimiento")
c_low, c_mod, c_high = st.columns(3)
with c_low:
    st.markdown(
        """
        <div class="risk-panel low" style="height:100%;">
            <h4 style="margin:0 0 0.4rem 0; color:#065F46; font-size:0.98rem;">Riesgo bajo (&lt; 30 %)</h4>
            <p style="font-size:0.87rem; color:#0F172A; margin-bottom:0.35rem;"><strong>Acción:</strong> Continuar con el mantenimiento preventivo programado.</p>
            <p style="font-size:0.84rem; color:#334155; margin-bottom:0;">Parámetros coherentes con operación estable; sostener monitoreo rutinario.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c_mod:
    st.markdown(
        """
        <div class="risk-panel mod" style="height:100%;">
            <h4 style="margin:0 0 0.4rem 0; color:#92400E; font-size:0.98rem;">Riesgo moderado (30 % – 69,9 %)</h4>
            <p style="font-size:0.87rem; color:#0F172A; margin-bottom:0.35rem;"><strong>Acción:</strong> Revisar condiciones operativas y planificar inspección.</p>
            <p style="font-size:0.84rem; color:#334155; margin-bottom:0;">Verificar diferencial térmico, carga de torque y desgaste de herramienta.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c_high:
    st.markdown(
        """
        <div class="risk-panel high" style="height:100%;">
            <h4 style="margin:0 0 0.4rem 0; color:#991B1B; font-size:0.98rem;">Riesgo elevado (≥ 70 %)</h4>
            <p style="font-size:0.87rem; color:#0F172A; margin-bottom:0.35rem;"><strong>Acción:</strong> Programar inspección técnica y mantenimiento preventivo.</p>
            <p style="font-size:0.84rem; color:#334155; margin-bottom:0;">Alta similitud con fallas históricas; intervenir antes de cargas críticas.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.expander("Fundamento técnico del modelo basado en datos históricos"):
    st.markdown(
        """
        - **Base histórica:** el sistema utiliza exclusivamente el dataset **AI4I 2020** (10.000 ciclos reales).
        - **Inferencia sin alteraciones:** los 300 árboles de Random Forest estiman el riesgo de falla frente al histórico aprendido sin modificar sus probabilidades.
        - **Criterio humano:** el puntaje orienta la programación de inspecciones y complementa el diagnóstico del personal técnico.
        """
    )

render_crisp_q(
    "Fase 5 · Despliegue",
    "Los tres registros de prueba reproducen en el sitio web exactamente las mismas predicciones y probabilidades obtenidas sobre modelo_fallas.pkl en el entorno de entrenamiento.",
)
