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
    badge="CRISP-ML(Q) · Fase 5 · Despliegue Operativo CNC",
    title="Evaluación del estado operativo de la maquinaria",
    subtitle=(
        "Panel interactivo conectado al modelo Random Forest entrenado para estimar el riesgo de falla "
        "en fresadoras CNC y recomendar acciones concretas de mantenimiento preventivo."
    ),
    tags=["Modelo Real: modelo_fallas.pkl", "6 Variables Físicas", "Semáforo Preventivo"],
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
            "accent_color": "#DC2626",
            "title_color": "#991B1B",
            "icon": "🚨",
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
            "accent_color": "#D97706",
            "title_color": "#92400E",
            "icon": "⚠️",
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
        "accent_color": "#059669",
        "title_color": "#065F46",
        "icon": "✅",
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

    # Coordenadas exactas de las 3 bandas: 0-30% (180°->126°), 30-70% (126°->54°), 70-100% (54°->0°)
    def arc_point(deg: float) -> tuple[float, float]:
        rad = math.radians(deg)
        return cx + r * math.cos(rad), cy - r * math.sin(rad)

    p0 = arc_point(180)
    p30 = arc_point(126)
    p70 = arc_point(54)
    p100 = arc_point(0)

    return f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:14px; padding:1rem 1.1rem; text-align:center; box-shadow:0 4px 14px rgba(11,25,44,0.04);">
        <div style="font-size:0.74rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#64748B; margin-bottom:0.25rem;">
            Indicador Gráfico de Riesgo
        </div>
        <svg viewBox="0 0 260 155" style="width:100%; max-width:260px; height:auto; display:block; margin:0 auto;">
            <path d="M {p0[0]:.1f} {p0[1]:.1f} A {r} {r} 0 0 1 {p30[0]:.1f} {p30[1]:.1f}" fill="none" stroke="#10B981" stroke-width="18" stroke-linecap="butt"/>
            <path d="M {p30[0]:.1f} {p30[1]:.1f} A {r} {r} 0 0 1 {p70[0]:.1f} {p70[1]:.1f}" fill="none" stroke="#F59E0B" stroke-width="18" stroke-linecap="butt"/>
            <path d="M {p70[0]:.1f} {p70[1]:.1f} A {r} {r} 0 0 1 {p100[0]:.1f} {p100[1]:.1f}" fill="none" stroke="#EF4444" stroke-width="18" stroke-linecap="butt"/>
            <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#0B192C" stroke-width="4" stroke-linecap="round"/>
            <circle cx="{cx}" cy="{cy}" r="7" fill="{accent}" stroke="#FFFFFF" stroke-width="2.5"/>
            <text x="30" y="140" font-size="10" fill="#64748B" font-weight="600">0%</text>
            <text x="122" y="18" font-size="10" fill="#64748B" font-weight="600">50%</text>
            <text x="218" y="140" font-size="10" fill="#64748B" font-weight="600">100%</text>
        </svg>
        <div style="font-size:1.75rem; font-weight:800; color:{accent}; line-height:1.1; margin-top:-0.2rem;">
            {pct:.2%}
        </div>
        <div style="font-size:0.84rem; font-weight:700; color:#0B192C; margin-top:0.2rem;">
            {risk_info['level']}
        </div>
    </div>
    """


# 1. Tres registros reales de prueba
st.subheader("1. Registros reales de ejemplo (AI4I 2020)")
st.caption(
    "Carga cualquiera de estos tres registros reales del conjunto de prueba en el formulario y luego presiona "
    "**\"EVALUAR NECESIDAD DE MANTENIMIENTO\"**."
)

preset_meta = [
    ("Operación estable", "preset-badge-low", "Riesgo bajo esperado", "Condiciones nominales y bajo desgaste de fresa."),
    ("Sobrecarga crítica", "preset-badge-high", "Riesgo elevado esperado", "Alta velocidad de husillo con exigencia crítica."),
    ("Alerta térmica intermedia", "preset-badge-mod", "Riesgo moderado esperado", "Diferencial térmico estrecho en lote tipo M."),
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
                    <div class="spec-item"><div class="spec-label">Husillo</div><div class="spec-val">{inp['Rotational speed [rpm]']} rpm</div></div>
                    <div class="spec-item"><div class="spec-label">Torque</div><div class="spec-val">{inp['Torque [Nm]']} Nm</div></div>
                    <div class="spec-item"><div class="spec-label">Desgaste</div><div class="spec-val">{inp['Tool wear [min]']} min</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            f"Cargar registro {case['product_id']}",
            key=f"btn_preset_{case['udi']}",
            type="secondary",
            use_container_width=True,
            on_click=apply_preset_case,
            args=(case,),
        )

if st.session_state["active_case_info"] is not None:
    loaded_case = st.session_state["active_case_info"]
    st.info(
        f"Registro real **UDI {loaded_case['udi']} ({loaded_case['product_id']})** cargado en el formulario. "
        "Presiona **\"EVALUAR NECESIDAD DE MANTENIMIENTO\"** para ejecutar la evaluación."
    )

# 2. Formulario de evaluación
st.subheader("2. Evaluación del estado operativo de la maquinaria")

with st.form("maintenance_evaluation_form"):
    col_g1, col_g2, col_g3 = st.columns(3)

    with col_g1:
        st.markdown(
            """
            <div class="sensor-group-header">
                <span class="sensor-group-title">⚙️ Lote y Ambiente</span>
                <span class="sensor-group-tag">Variables 1–2</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        product_type = st.selectbox(
            "🏷️ Tipo de producto (Type)",
            options=PRODUCT_TYPES,
            key="input_type",
        )
        st.markdown(
            '<div class="param-hint">Calidad de la pieza mecanizada en fresadora: L (baja), M (media) o H (alta).</div>',
            unsafe_allow_html=True,
        )
        air_temp = st.number_input(
            "🌡️ Temperatura del aire [K]",
            min_value=280.0,
            max_value=330.0,
            step=0.1,
            format="%.1f",
            key="input_air_temp",
        )
        st.markdown(
            '<div class="param-hint">Temperatura ambiental de la nave junto a la máquina (rango AI4I: 295.3 – 304.5 K).</div>',
            unsafe_allow_html=True,
        )

    with col_g2:
        st.markdown(
            """
            <div class="sensor-group-header">
                <span class="sensor-group-title">🔥 Proceso y Husillo</span>
                <span class="sensor-group-tag">Variables 3–4</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        process_temp = st.number_input(
            "🔥 Temperatura del proceso [K]",
            min_value=290.0,
            max_value=340.0,
            step=0.1,
            format="%.1f",
            key="input_proc_temp",
        )
        st.markdown(
            '<div class="param-hint">Temperatura interna en zona de mecanizado (rango AI4I: 305.7 – 313.8 K).</div>',
            unsafe_allow_html=True,
        )
        rotational_speed = st.number_input(
            "⚡ Velocidad de rotación [rpm]",
            min_value=500,
            max_value=3500,
            step=10,
            key="input_rpm",
        )
        st.markdown(
            '<div class="param-hint">Revoluciones por minuto del husillo principal (rango AI4I: 1.168 – 2.886 rpm).</div>',
            unsafe_allow_html=True,
        )

    with col_g3:
        st.markdown(
            """
            <div class="sensor-group-header">
                <span class="sensor-group-title">🔩 Esfuerzo y Herramienta</span>
                <span class="sensor-group-tag">Variables 5–6</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        torque = st.number_input(
            "🔩 Torque [Nm]",
            min_value=0.0,
            max_value=120.0,
            step=0.5,
            format="%.1f",
            key="input_torque",
        )
        st.markdown(
            '<div class="param-hint">Fuerza de torsión aplicada durante el arranque de viruta (rango AI4I: 3.8 – 76.6 Nm).</div>',
            unsafe_allow_html=True,
        )
        tool_wear = st.number_input(
            "⏱️ Desgaste de herramienta [min]",
            min_value=0,
            max_value=300,
            step=1,
            key="input_wear",
        )
        st.markdown(
            '<div class="param-hint">Minutos acumulados de desgaste en el filo de la fresa (rango AI4I: 0 – 253 min).</div>',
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

    st.subheader("3. Resultados de la evaluación")

    col_gauge, col_panel = st.columns([0.9, 1.5])
    with col_gauge:
        st.markdown(build_risk_gauge_svg(proba_failure, risk_info), unsafe_allow_html=True)

    with col_panel:
        st.markdown(
            f"""
            <div class="risk-panel {risk_info['panel_class']}">
                <div style="font-size:0.78rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:{risk_info['title_color']}; margin-bottom:0.25rem;">
                    Resultado del Modelo Random Forest · Umbral binario: {"Alerta (1)" if pred_class == 1 else "Normal (0)"}
                </div>
                <h3 style="margin:0 0 0.55rem 0; color:{risk_info['title_color']};">
                    {risk_info['icon']} {risk_info['level']} — {proba_failure:.2%} de riesgo estimado
                </h3>
                <p style="margin:0 0 0.55rem 0; color:#0B192C;">
                    <strong>Recomendación de mantenimiento:</strong> {risk_info['action']}
                </p>
                <p style="margin:0 0 0.55rem 0; color:#334155; font-size:0.92rem;">
                    <strong>Interpretación operativa:</strong> {risk_info['meaning']}
                </p>
                <p style="margin:0; color:#334155; font-size:0.92rem;">
                    <strong>Plan técnico sugerido:</strong> {risk_info['steps']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        f"**Aclaración técnica sobre el porcentaje ({proba_failure:.2%}):** corresponde al **riesgo estimado de falla** "
        "calculado por el modelo Random Forest a partir de patrones históricos del conjunto AI4I 2020. "
        "**No debe interpretarse como una probabilidad exacta de que el mantenimiento sea necesario**, sino como un "
        "indicador objetivo de apoyo para priorizar revisiones preventivas."
    )

    temp_diff = process_temp - air_temp
    overstrain_proxy = torque * tool_wear
    with st.expander("Sección técnica: estimación histórica del riesgo y vector enviado al modelo"):
        st.markdown(
            """
            El sistema ejecuta directamente el artefacto entrenado **`modelo_fallas.pkl`** (Pipeline de Scikit-learn con
            `OneHotEncoder` + `RandomForestClassifier` de 300 árboles entrenado sobre **10.000 registros históricos** de AI4I 2020).
            El modelo evalúa simultáneamente las 6 variables físicas para estimar el riesgo de falla sin alterar sus probabilidades reales.
            """
        )
        st.dataframe(input_df, use_container_width=True, hide_index=True)
        st.write(
            f"- **Diferencial térmico (Proceso − Aire):** `{temp_diff:.1f} K`\n"
            f"- **Producto Torque × Desgaste:** `{overstrain_proxy:.1f} Nm·min`\n"
            f"- **Probabilidad complementaria de operación estable:** `{proba_normal:.2%}`"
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
                    f"**Registro histórico contrastado (UDI {case['udi']} · {case['product_id']}):** "
                    f"Etiqueta real en AI4I 2020 = `{case['actual_failure']}` (Diagnóstico histórico: `{modes}`)."
                )
                break

# 4. Sección dedicada: Recomendación de mantenimiento
st.subheader("4. Recomendación de mantenimiento")
st.markdown(
    "Guía de decisiones preventivas asociada a cada nivel de riesgo calculado por el modelo:"
)

c_low, c_mod, c_high = st.columns(3)
with c_low:
    st.markdown(
        """
        <div class="risk-panel low" style="height:100%;">
            <h4 style="margin-top:0; color:#065F46;">✅ Riesgo bajo (&lt; 30 %)</h4>
            <p style="font-size:0.88rem; color:#0B192C;"><strong>Decisión:</strong> Continuar con el mantenimiento preventivo programado.</p>
            <p style="font-size:0.85rem; color:#334155; margin-bottom:0;">Operación alineada con ciclos estables; mantener monitoreo rutinario y calendario estándar de herramienta.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c_mod:
    st.markdown(
        """
        <div class="risk-panel mod" style="height:100%;">
            <h4 style="margin-top:0; color:#92400E;">⚠️ Riesgo moderado (30 % – 69,9 %)</h4>
            <p style="font-size:0.88rem; color:#0B192C;"><strong>Decisión:</strong> Revisar condiciones operativas y planificar inspección.</p>
            <p style="font-size:0.85rem; color:#334155; margin-bottom:0;">Auditar diferencial térmico, carga de torque y desgaste acumulado en la próxima ventana operativa.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c_high:
    st.markdown(
        """
        <div class="risk-panel high" style="height:100%;">
            <h4 style="margin-top:0; color:#991B1B;">🚨 Riesgo elevado (≥ 70 %)</h4>
            <p style="font-size:0.88rem; color:#0B192C;"><strong>Decisión:</strong> Programar inspección técnica y mantenimiento preventivo prioritario.</p>
            <p style="font-size:0.85rem; color:#334155; margin-bottom:0;">Alta similitud con fallas históricas; intervenir antes de nuevas cargas críticas para evitar paradas imprevistas.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.expander("Fundamento técnico del modelo basado en datos históricos"):
    st.markdown(
        """
        - **Datos reales:** El sistema utiliza exclusivamente el dataset **AI4I 2020** (10.000 ciclos reales de manufactura).
        - **Inferencia sin alteraciones:** Los 300 árboles del Random Forest calculan la proporción ponderada de riesgo frente a patrones históricos de falla sin modificar los umbrales originales del modelo.
        - **Supervisión técnica:** El sistema respalda la planificación de mantenimiento CNC, complementando la inspección física del personal especializado.
        """
    )

render_crisp_q(
    "Fase 5 · Despliegue",
    "Se verificó que el formulario envía exactamente las 6 columnas en el orden del entrenamiento hacia modelo_fallas.pkl y presenta el riesgo real estimado mediante semáforo visual y recomendaciones de mantenimiento preventivo.",
)
