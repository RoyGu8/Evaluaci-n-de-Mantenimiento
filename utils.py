"""Módulo de utilidades compartidas para la aplicación Streamlit de mantenimiento preventivo CNC."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
MODEL_PATH = BASE_DIR / "modelo_fallas.pkl"
RESULTS_PATH = BASE_DIR / "assets" / "resultados_modelo.json"
ASSETS_DIR = BASE_DIR / "assets"
CNC_IMAGE_PATH = ASSETS_DIR / "fresadora_cnc.png"

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"
EXCLUDED_COLUMNS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
PRODUCT_TYPES = ["L", "M", "H"]

CRISP_PHASES = [
    (1, "Negocio y Datos"),
    (2, "Preparación"),
    (3, "Modelado"),
    (4, "Evaluación"),
    (5, "Despliegue"),
    (6, "Monitoreo"),
]


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Carga el conjunto de datos real AI4I 2020 desde el archivo CSV."""
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner=False)
def load_model():
    """Carga el pipeline entrenado de scikit-learn desde disco."""
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_results() -> dict[str, Any]:
    """Carga las métricas, parámetros y casos reales verificados generados en el entrenamiento."""
    with open(RESULTS_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def _load_cnc_image_b64() -> str | None:
    """Lee la imagen CNC como base64 para incrustarla de forma responsiva en la portada."""
    if not CNC_IMAGE_PATH.exists():
        return None
    return base64.b64encode(CNC_IMAGE_PATH.read_bytes()).decode("ascii")


def build_prediction_input(
    product_type: str,
    air_temp: float,
    process_temp: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
) -> pd.DataFrame:
    """Construye un DataFrame con exactamente las 6 columnas y el orden usado en entrenamiento."""
    return pd.DataFrame(
        [
            {
                "Type": product_type,
                "Air temperature [K]": float(air_temp),
                "Process temperature [K]": float(process_temp),
                "Rotational speed [rpm]": float(rotational_speed),
                "Torque [Nm]": float(torque),
                "Tool wear [min]": float(tool_wear),
            }
        ],
        columns=FEATURE_COLUMNS,
    )


def inject_custom_css() -> None:
    """Inyecta el sistema de diseño industrial CNC (azul marino, azul eléctrico y fondos claros)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --navy-950: #071222;
            --navy-900: #0B192C;
            --navy-800: #132B4C;
            --navy-700: #1E3A5F;
            --electric-blue: #0066FF;
            --electric-blue-hover: #0052CC;
            --electric-soft: #EBF3FF;
            --bg-canvas: #F4F7FB;
            --surface: #FFFFFF;
            --border-subtle: #E2E8F0;
            --text-primary: #0B192C;
            --text-secondary: #475569;
            --risk-low: #059669;
            --risk-low-bg: #ECFDF5;
            --risk-low-border: #A7F3D0;
            --risk-mod: #D97706;
            --risk-mod-bg: #FFFBEB;
            --risk-mod-border: #FDE68A;
            --risk-high: #DC2626;
            --risk-high-bg: #FEF2F2;
            --risk-high-border: #FECACA;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: var(--text-primary);
        }

        /* Fondo general claro */
        [data-testid="stAppViewContainer"] {
            background-color: var(--bg-canvas);
        }
        [data-testid="stHeader"] {
            background-color: rgba(244, 247, 251, 0.85);
            backdrop-filter: blur(8px);
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 3rem;
            max-width: 1220px;
        }

        /* Barra lateral Azul Marino Oscuro */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, var(--navy-950) 0%, var(--navy-900) 55%, var(--navy-800) 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        [data-testid="stSidebarNav"] {
            padding-top: 0.4rem;
        }
        [data-testid="stSidebarNav"] a {
            border-radius: 10px;
            margin: 0.15rem 0.5rem;
            padding: 0.55rem 0.85rem;
            transition: all 0.18s ease;
            border: 1px solid transparent;
        }
        [data-testid="stSidebarNav"] a:hover {
            background: rgba(0, 102, 255, 0.16);
            border-color: rgba(0, 102, 255, 0.35);
            color: #FFFFFF !important;
        }
        [data-testid="stSidebarNav"] a[aria-current="page"] {
            background: linear-gradient(90deg, var(--electric-blue) 0%, #1D4ED8 100%);
            color: #FFFFFF !important;
            font-weight: 600;
            box-shadow: 0 4px 12px rgba(0, 102, 255, 0.35);
        }
        [data-testid="stSidebarNav"] a span {
            color: inherit !important;
            font-size: 0.92rem;
        }

        /* Marca lateral */
        .sidebar-brand {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 12px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.9rem;
        }
        .sidebar-brand-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #FFFFFF !important;
            letter-spacing: -0.01em;
            margin-bottom: 0.25rem;
        }
        .sidebar-brand-sub {
            font-size: 0.76rem;
            color: #93C5FD !important;
            line-height: 1.35;
        }
        .sidebar-status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            background: #10B981;
            border-radius: 50%;
            margin-right: 6px;
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22);
        }

        /* Encabezado Hero Industrial */
        .hero-shell {
            background: linear-gradient(135deg, var(--navy-950) 0%, var(--navy-900) 52%, var(--navy-800) 100%);
            color: #F8FAFC;
            padding: 1.85rem 2.1rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            border: 1px solid rgba(59, 130, 246, 0.25);
            box-shadow: 0 12px 30px -8px rgba(11, 25, 44, 0.28);
            position: relative;
            overflow: hidden;
        }
        .hero-shell::after {
            content: "";
            position: absolute;
            top: -40px;
            right: -40px;
            width: 220px;
            height: 220px;
            background: radial-gradient(circle, rgba(0, 102, 255, 0.24) 0%, transparent 70%);
            pointer-events: none;
        }
        .hero-grid {
            display: grid;
            grid-template-columns: 1.35fr 0.95fr;
            gap: 1.75rem;
            align-items: center;
        }
        .hero-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(0, 102, 255, 0.22);
            border: 1px solid rgba(96, 165, 250, 0.45);
            color: #DBEAFE;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            margin-bottom: 0.85rem;
        }
        .hero-shell h1 {
            color: #FFFFFF !important;
            font-size: 1.88rem !important;
            line-height: 1.22 !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em;
            margin: 0 0 0.65rem 0 !important;
        }
        .hero-shell p {
            color: #CBD5E1;
            font-size: 0.98rem;
            line-height: 1.58;
            margin: 0;
        }
        .hero-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 1rem;
        }
        .hero-tag {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.14);
            color: #E2E8F0;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.28rem 0.68rem;
            border-radius: 8px;
        }
        .hero-media-frame {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(147, 197, 253, 0.28);
            border-radius: 14px;
            padding: 0.45rem;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.25);
        }
        .hero-media-frame img {
            width: 100%;
            height: 225px;
            object-fit: cover;
            border-radius: 10px;
            display: block;
        }
        .hero-media-caption {
            font-size: 0.74rem;
            color: #93C5FD;
            text-align: center;
            padding: 0.35rem 0.25rem 0.1rem 0.25rem;
            font-weight: 500;
        }

        /* Stepper horizontal CRISP-ML(Q) */
        .crisp-stepper {
            display: grid;
            grid-template-columns: repeat(6, 1fr);
            gap: 0.5rem;
            margin: 0 0 1.4rem 0;
        }
        .crisp-step {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 0.55rem 0.65rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.79rem;
            color: var(--text-secondary);
            box-shadow: 0 1px 4px rgba(11, 25, 44, 0.03);
        }
        .crisp-step.done {
            border-color: #BFDBFE;
            background: #F8FAFF;
            color: var(--navy-800);
        }
        .crisp-step.active {
            border-color: var(--electric-blue);
            background: var(--electric-soft);
            color: var(--navy-900);
            font-weight: 700;
            box-shadow: 0 3px 10px rgba(0, 102, 255, 0.12);
        }
        .crisp-step-num {
            width: 22px;
            height: 22px;
            border-radius: 999px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.73rem;
            font-weight: 700;
            flex-shrink: 0;
            background: #E2E8F0;
            color: var(--navy-900);
        }
        .crisp-step.done .crisp-step-num {
            background: #DBEAFE;
            color: var(--electric-blue);
        }
        .crisp-step.active .crisp-step-num {
            background: var(--electric-blue);
            color: #FFFFFF;
        }

        /* KPI Metric Cards de Streamlit */
        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-top: 3px solid var(--electric-blue);
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 4px 14px rgba(11, 25, 44, 0.04);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.80rem !important;
            font-weight: 600 !important;
            color: var(--text-secondary) !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.55rem !important;
            font-weight: 800 !important;
            color: var(--navy-900) !important;
            font-variant-numeric: tabular-nums;
        }

        /* Tarjetas blancas elegantes */
        .info-card {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 4px 16px rgba(11, 25, 44, 0.04);
        }
        .info-card h4 {
            color: var(--navy-900);
            margin-top: 0;
            margin-bottom: 0.5rem;
            font-size: 1.03rem;
            font-weight: 700;
        }
        .info-card p, .info-card li {
            color: var(--text-secondary);
            font-size: 0.92rem;
            line-height: 1.55;
        }

        /* Tarjetas de parámetros del formulario */
        .sensor-group-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 0.55rem;
            margin-bottom: 0.85rem;
        }
        .sensor-group-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: var(--navy-900);
        }
        .sensor-group-tag {
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--electric-blue);
            background: var(--electric-soft);
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
        }
        .param-hint {
            font-size: 0.78rem;
            color: var(--text-secondary);
            margin-top: -0.35rem;
            margin-bottom: 0.75rem;
            line-height: 1.38;
        }

        /* Tarjetas de casos reales de prueba */
        .preset-card {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 1.1rem 1.15rem;
            box-shadow: 0 4px 14px rgba(11, 25, 44, 0.04);
            margin-bottom: 0.5rem;
        }
        .preset-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.4rem;
        }
        .preset-id {
            font-size: 0.75rem;
            font-weight: 700;
            color: var(--navy-800);
            background: #E2E8F0;
            padding: 0.18rem 0.55rem;
            border-radius: 6px;
        }
        .preset-badge-low {
            font-size: 0.72rem; font-weight: 700; color: var(--risk-low);
            background: var(--risk-low-bg); border: 1px solid var(--risk-low-border);
            padding: 0.16rem 0.55rem; border-radius: 999px;
        }
        .preset-badge-mod {
            font-size: 0.72rem; font-weight: 700; color: var(--risk-mod);
            background: var(--risk-mod-bg); border: 1px solid var(--risk-mod-border);
            padding: 0.16rem 0.55rem; border-radius: 999px;
        }
        .preset-badge-high {
            font-size: 0.72rem; font-weight: 700; color: var(--risk-high);
            background: var(--risk-high-bg); border: 1px solid var(--risk-high-border);
            padding: 0.16rem 0.55rem; border-radius: 999px;
        }
        .preset-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: var(--navy-900);
            margin-bottom: 0.3rem;
        }
        .preset-desc {
            font-size: 0.82rem;
            color: var(--text-secondary);
            margin-bottom: 0.75rem;
            line-height: 1.4;
        }
        .spec-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.4rem;
        }
        .spec-item {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.38rem 0.5rem;
        }
        .spec-label {
            font-size: 0.68rem;
            color: #64748B;
            text-transform: uppercase;
            font-weight: 600;
        }
        .spec-val {
            font-size: 0.84rem;
            font-weight: 700;
            color: var(--navy-900);
            font-variant-numeric: tabular-nums;
        }

        /* Tarjetas de resultado de riesgo */
        .risk-panel {
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 6px 20px rgba(11, 25, 44, 0.05);
        }
        .risk-panel.low {
            background: var(--risk-low-bg);
            border: 1px solid var(--risk-low-border);
            border-left: 6px solid var(--risk-low);
        }
        .risk-panel.mod {
            background: var(--risk-mod-bg);
            border: 1px solid var(--risk-mod-border);
            border-left: 6px solid var(--risk-mod);
        }
        .risk-panel.high {
            background: var(--risk-high-bg);
            border: 1px solid var(--risk-high-border);
            border-left: 6px solid var(--risk-high);
        }

        /* Control de Calidad CRISP-ML(Q) */
        .crisp-q-box {
            background: var(--surface);
            border: 1px solid #BFDBFE;
            border-left: 5px solid var(--electric-blue);
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin: 1.35rem 0 0.5rem 0;
            box-shadow: 0 4px 12px rgba(0, 102, 255, 0.05);
        }
        .crisp-q-title {
            font-size: 0.77rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--electric-blue);
            margin-bottom: 0.3rem;
        }
        .crisp-q-body {
            font-size: 0.92rem;
            color: var(--navy-900);
            line-height: 1.52;
        }

        /* Diagrama de flujo horizontal */
        .arch-flow {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.75rem;
            margin: 0.75rem 0 1.25rem 0;
        }
        .arch-node {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-top: 3px solid var(--navy-800);
            border-radius: 12px;
            padding: 0.95rem 1rem;
            box-shadow: 0 3px 10px rgba(11, 25, 44, 0.04);
        }
        .arch-node-step {
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--electric-blue);
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .arch-node-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: var(--navy-900);
            margin-bottom: 0.3rem;
        }
        .arch-node-desc {
            font-size: 0.82rem;
            color: var(--text-secondary);
            line-height: 1.45;
        }

        /* Botones principales y secundarios */
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {
            background: linear-gradient(90deg, var(--electric-blue) 0%, #1D4ED8 100%) !important;
            border: none !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            letter-spacing: 0.03em;
            border-radius: 10px !important;
            padding: 0.65rem 1.25rem !important;
            box-shadow: 0 6px 16px rgba(0, 102, 255, 0.26) !important;
            transition: transform 0.12s ease, box-shadow 0.15s ease;
        }
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {
            background: linear-gradient(90deg, var(--electric-blue-hover) 0%, #1E40AF 100%) !important;
            box-shadow: 0 8px 20px rgba(0, 102, 255, 0.34) !important;
        }
        .stButton > button[kind="secondary"] {
            background: var(--surface) !important;
            border: 1px solid #CBD5E1 !important;
            color: var(--navy-900) !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            padding: 0.45rem 0.9rem !important;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: var(--electric-blue) !important;
            color: var(--electric-blue) !important;
            background: var(--electric-soft) !important;
        }

        /* Contenedor de formulario limpio */
        [data-testid="stForm"] {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 1.35rem 1.45rem;
            box-shadow: 0 6px 20px rgba(11, 25, 44, 0.05);
        }

        /* Responsividad Tablet y Móvil */
        @media (max-width: 992px) {
            .hero-grid {
                grid-template-columns: 1fr;
            }
            .crisp-stepper {
                grid-template-columns: repeat(3, 1fr);
            }
            .arch-flow {
                grid-template-columns: repeat(2, 1fr);
            }
        }
        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.9rem;
                padding-right: 0.9rem;
                padding-top: 1rem;
            }
            .hero-shell {
                padding: 1.25rem 1.15rem;
            }
            .hero-shell h1 {
                font-size: 1.38rem !important;
            }
            .hero-media-frame img {
                height: 180px;
            }
            .crisp-stepper {
                grid-template-columns: repeat(2, 1fr);
            }
            .arch-flow {
                grid-template-columns: 1fr;
            }
            .spec-grid {
                grid-template-columns: repeat(2, 1fr);
            }
            [data-testid="stForm"] {
                padding: 1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Renderiza el encabezado institucional en la barra lateral oscura."""
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">⚙️ CNC PredictOps</div>
            <div class="sidebar-brand-sub">
                <span class="sidebar-status-dot"></span>Plataforma de Mantenimiento Preventivo<br>
                AI4I 2020 · Random Forest · CRISP-ML(Q)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(badge: str, title: str, subtitle: str, tags: list[str] | None = None) -> None:
    """Renderiza el encabezado visual industrial de cada sección."""
    tags_html = ""
    if tags:
        pills = "".join(f'<span class="hero-tag">{t}</span>' for t in tags)
        tags_html = f'<div class="hero-tags">{pills}</div>'
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-eyebrow">{badge}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
            {tags_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home_hero(title: str, subtitle: str) -> None:
    """Renderiza la portada principal con imagen de fresadora CNC e indicador predictivo."""
    b64_img = _load_cnc_image_b64()
    if b64_img:
        media_block = (
            '<div class="hero-media-frame">'
            f'<img src="data:image/png;base64,{b64_img}" alt="Fresadora CNC industrial de 5 ejes" />'
            '<div class="hero-media-caption">Centro de mecanizado CNC · Monitoreo predictivo activo</div>'
            "</div>"
        )
        grid_start = '<div class="hero-grid"><div>'
        grid_end = f"</div>{media_block}</div>"
    else:
        grid_start = "<div>"
        grid_end = "</div>"

    st.markdown(
        f"""
        <div class="hero-shell">
            {grid_start}
                <div class="hero-eyebrow">
                    <span class="sidebar-status-dot"></span>
                    Plataforma de Mantenimiento Predictivo Industrial · CRISP-ML(Q)
                </div>
                <h1>{title}</h1>
                <p>{subtitle}</p>
                <div class="hero-tags">
                    <span class="hero-tag">Dataset AI4I 2020 (10.000 ciclos)</span>
                    <span class="hero-tag">Random Forest Classifier</span>
                    <span class="hero-tag">Evaluación en Tiempo Real</span>
                </div>
            {grid_end}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_crisp_stepper(active_phase: int) -> None:
    """Muestra un indicador de progreso visual con las 6 fases de CRISP-ML(Q)."""
    items = []
    for num, label in CRISP_PHASES:
        if num < active_phase:
            cls = "crisp-step done"
        elif num == active_phase:
            cls = "crisp-step active"
        else:
            cls = "crisp-step"
        items.append(
            f'<div class="{cls}"><span class="crisp-step-num">{num}</span><span>{label}</span></div>'
        )
    st.markdown(f'<div class="crisp-stepper">{"".join(items)}</div>', unsafe_allow_html=True)


def render_crisp_q(phase_label: str, quality_statement: str) -> None:
    """Muestra la verificación de calidad (Q) correspondiente a la fase CRISP-ML(Q)."""
    st.markdown(
        f"""
        <div class="crisp-q-box">
            <div class="crisp-q-title">Control de Calidad (Q) · {phase_label}</div>
            <div class="crisp-q-body">{quality_statement}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
