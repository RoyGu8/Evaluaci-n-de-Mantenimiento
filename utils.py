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
    """Carga el pipeline entrenado; si hay incompatibilidad de pickle entre SO/versiones, lo reconstruye de forma determinista."""
    try:
        model = joblib.load(MODEL_PATH)
        sample = build_prediction_input("M", 299.3, 309.3, 1471, 46.0, 42)
        _ = model.predict_proba(sample)
        return model
    except Exception:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder

        df = load_dataset()
        X = df[FEATURE_COLUMNS].copy()
        y = df[TARGET_COLUMN].copy()
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
                ("num", "passthrough", [c for c in FEATURE_COLUMNS if c != "Type"]),
            ]
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        min_samples_leaf=2,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
        return pipeline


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
    """Sistema de diseño sobrio de ingeniería industrial (sin ornamentos excesivos)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

        :root {
            --navy-950: #091322;
            --navy-900: #0F1E36;
            --navy-800: #172B4D;
            --electric-blue: #0057E7;
            --electric-blue-hover: #0046BD;
            --electric-soft: #EEF4FF;
            --bg-canvas: #F5F7FA;
            --surface: #FFFFFF;
            --border-subtle: #DCE3EC;
            --text-primary: #0F172A;
            --text-secondary: #475569;
            --text-muted: #64748B;
            --risk-low: #047857;
            --risk-low-bg: #F0FDF4;
            --risk-low-border: #BBF7D0;
            --risk-mod: #B45309;
            --risk-mod-bg: #FFFBEB;
            --risk-mod-border: #FDE68A;
            --risk-high: #B91C1C;
            --risk-high-bg: #FEF2F2;
            --risk-high-border: #FECACA;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: var(--text-primary);
        }

        code, .mono {
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
        }

        [data-testid="stAppViewContainer"] {
            background-color: var(--bg-canvas);
        }
        [data-testid="stHeader"] {
            background-color: rgba(245, 247, 250, 0.90);
            backdrop-filter: blur(6px);
        }

        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.75rem;
            max-width: 1180px;
        }

        /* Sidebar Azul Marino Sobrio */
        [data-testid="stSidebar"] {
            background: var(--navy-900);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        [data-testid="stSidebar"] * {
            color: #CBD5E1;
        }
        [data-testid="stSidebarNav"] {
            padding-top: 0.25rem;
        }
        [data-testid="stSidebarNav"] a {
            border-radius: 6px;
            margin: 0.12rem 0.5rem;
            padding: 0.5rem 0.75rem;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        [data-testid="stSidebarNav"] a:hover {
            background: rgba(255, 255, 255, 0.07);
            color: #FFFFFF !important;
        }
        [data-testid="stSidebarNav"] a[aria-current="page"] {
            background: var(--electric-blue);
            color: #FFFFFF !important;
            font-weight: 600;
        }
        [data-testid="stSidebarNav"] a span {
            color: inherit !important;
            font-size: 0.89rem;
        }

        .sidebar-brand {
            border-bottom: 1px solid rgba(255, 255, 255, 0.10);
            padding: 0.2rem 0.25rem 0.95rem 0.25rem;
            margin-bottom: 0.85rem;
        }
        .sidebar-brand-code {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #60A5FA !important;
            margin-bottom: 0.25rem;
        }
        .sidebar-brand-title {
            font-size: 1rem;
            font-weight: 700;
            color: #FFFFFF !important;
            line-height: 1.25;
        }
        .sidebar-brand-sub {
            font-size: 0.76rem;
            color: #94A3B8 !important;
            margin-top: 0.25rem;
        }

        /* Encabezados limpios */
        .page-header {
            background: var(--navy-900);
            color: #F8FAFC;
            padding: 1.5rem 1.85rem;
            border-radius: 10px;
            margin-bottom: 1.1rem;
            border-left: 4px solid var(--electric-blue);
        }
        .page-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #93C5FD;
            margin-bottom: 0.45rem;
        }
        .page-header h1 {
            color: #FFFFFF !important;
            font-size: 1.62rem !important;
            line-height: 1.25 !important;
            font-weight: 700 !important;
            letter-spacing: -0.015em;
            margin: 0 0 0.45rem 0 !important;
        }
        .page-header p {
            color: #CBD5E1;
            font-size: 0.94rem;
            line-height: 1.55;
            margin: 0;
            max-width: 78ch;
        }
        .header-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 1.1rem;
            margin-top: 0.95rem;
            padding-top: 0.75rem;
            border-top: 1px solid rgba(255, 255, 255, 0.12);
            font-size: 0.78rem;
            color: #94A3B8;
        }
        .header-meta strong {
            color: #E2E8F0;
            font-weight: 600;
        }

        /* Portada principal */
        .home-banner {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 1.65rem 1.85rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .home-grid {
            display: grid;
            grid-template-columns: 1.3fr 1fr;
            gap: 1.75rem;
            align-items: center;
        }
        .home-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--electric-blue);
            margin-bottom: 0.65rem;
        }
        .live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10B981;
            display: inline-block;
        }
        .home-banner h1 {
            color: var(--navy-900) !important;
            font-size: 1.75rem !important;
            line-height: 1.22 !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
            margin: 0 0 0.7rem 0 !important;
        }
        .home-banner p {
            color: var(--text-secondary);
            font-size: 0.96rem;
            line-height: 1.58;
            margin: 0 0 1rem 0;
        }
        .home-author-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem 1.5rem;
            padding-top: 0.85rem;
            border-top: 1px solid var(--border-subtle);
            font-size: 0.82rem;
            color: var(--text-secondary);
        }
        .home-author-bar strong {
            color: var(--navy-900);
        }
        .cnc-frame {
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            overflow: hidden;
            background: var(--navy-950);
        }
        .cnc-frame img {
            width: 100%;
            height: 235px;
            object-fit: cover;
            display: block;
        }
        .cnc-caption {
            background: var(--navy-900);
            color: #CBD5E1;
            font-size: 0.75rem;
            padding: 0.45rem 0.75rem;
            display: flex;
            justify-content: space-between;
            font-family: 'JetBrains Mono', monospace;
        }

        /* Barra de progreso CRISP-ML(Q) minimalista */
        .crisp-bar {
            display: grid;
            grid-template-columns: repeat(6, 1fr);
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            overflow: hidden;
            margin-bottom: 1.25rem;
        }
        .crisp-item {
            padding: 0.5rem 0.65rem;
            font-size: 0.77rem;
            color: var(--text-muted);
            border-right: 1px solid var(--border-subtle);
            display: flex;
            align-items: center;
            gap: 0.45rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .crisp-item:last-child {
            border-right: none;
        }
        .crisp-item.done {
            color: var(--navy-900);
            background: #FAFCFF;
        }
        .crisp-item.active {
            background: var(--electric-soft);
            color: var(--electric-blue);
            font-weight: 700;
            box-shadow: inset 0 -2px 0 var(--electric-blue);
        }
        .crisp-num {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
        }

        /* KPIs limpios */
        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            padding: 0.9rem 1rem;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.75rem !important;
            font-weight: 600 !important;
            color: var(--text-muted) !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.48rem !important;
            font-weight: 700 !important;
            color: var(--navy-900) !important;
            font-variant-numeric: tabular-nums;
        }

        /* Paneles de contenido */
        .panel {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.85rem;
        }
        .panel-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--electric-blue);
            margin-bottom: 0.3rem;
        }
        .panel h4 {
            color: var(--navy-900);
            margin: 0 0 0.45rem 0;
            font-size: 1rem;
            font-weight: 650;
        }
        .panel p, .panel li {
            color: var(--text-secondary);
            font-size: 0.91rem;
            line-height: 1.55;
        }

        /* Formulario técnico */
        .field-group-title {
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--navy-800);
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 0.45rem;
            margin-bottom: 0.8rem;
        }
        .param-hint {
            font-size: 0.77rem;
            color: var(--text-muted);
            margin-top: -0.35rem;
            margin-bottom: 0.75rem;
            line-height: 1.38;
        }

        /* Tarjetas de registros de prueba */
        .preset-card {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            padding: 1rem 1.05rem;
            margin-bottom: 0.5rem;
        }
        .preset-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }
        .preset-id {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
            color: var(--navy-800);
            background: #EEF2F6;
            padding: 0.16rem 0.5rem;
            border-radius: 4px;
        }
        .tag-low {
            font-size: 0.71rem; font-weight: 600; color: var(--risk-low);
            background: var(--risk-low-bg); border: 1px solid var(--risk-low-border);
            padding: 0.14rem 0.5rem; border-radius: 4px;
        }
        .tag-mod {
            font-size: 0.71rem; font-weight: 600; color: var(--risk-mod);
            background: var(--risk-mod-bg); border: 1px solid var(--risk-mod-border);
            padding: 0.14rem 0.5rem; border-radius: 4px;
        }
        .tag-high {
            font-size: 0.71rem; font-weight: 600; color: var(--risk-high);
            background: var(--risk-high-bg); border: 1px solid var(--risk-high-border);
            padding: 0.14rem 0.5rem; border-radius: 4px;
        }
        .preset-title {
            font-size: 0.94rem;
            font-weight: 650;
            color: var(--navy-900);
            margin-bottom: 0.25rem;
        }
        .preset-desc {
            font-size: 0.81rem;
            color: var(--text-secondary);
            margin-bottom: 0.7rem;
            line-height: 1.4;
        }
        .spec-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.38rem;
        }
        .spec-item {
            background: #F8FAFC;
            border: 1px solid #E5E9F0;
            border-radius: 5px;
            padding: 0.35rem 0.48rem;
        }
        .spec-label {
            font-size: 0.66rem;
            color: var(--text-muted);
            text-transform: uppercase;
            font-weight: 600;
        }
        .spec-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.80rem;
            font-weight: 600;
            color: var(--navy-900);
        }

        /* Paneles de resultado */
        .risk-panel {
            border-radius: 8px;
            padding: 1.25rem 1.4rem;
            background: var(--surface);
            border: 1px solid var(--border-subtle);
        }
        .risk-panel.low {
            background: var(--risk-low-bg);
            border-color: var(--risk-low-border);
            border-left: 5px solid var(--risk-low);
        }
        .risk-panel.mod {
            background: var(--risk-mod-bg);
            border-color: var(--risk-mod-border);
            border-left: 5px solid var(--risk-mod);
        }
        .risk-panel.high {
            background: var(--risk-high-bg);
            border-color: var(--risk-high-border);
            border-left: 5px solid var(--risk-high);
        }

        /* Criterio de éxito y Control de calidad */
        .success-box {
            background: var(--surface);
            border: 1px solid #BFDBFE;
            border-left: 4px solid var(--electric-blue);
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin: 0.75rem 0 1.1rem 0;
        }
        .crisp-q-box {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-left: 4px solid var(--navy-900);
            border-radius: 8px;
            padding: 0.95rem 1.2rem;
            margin: 1.35rem 0 0.4rem 0;
        }
        .crisp-q-title {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--navy-800);
            margin-bottom: 0.28rem;
        }
        .crisp-q-body {
            font-size: 0.90rem;
            color: var(--text-secondary);
            line-height: 1.5;
        }

        /* Flujo horizontal 4 pasos */
        .arch-flow {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.75rem;
            margin: 0.6rem 0 1.15rem 0;
        }
        .arch-node {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-top: 3px solid var(--navy-900);
            border-radius: 8px;
            padding: 0.9rem 1rem;
        }
        .arch-node-step {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.69rem;
            font-weight: 600;
            color: var(--electric-blue);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }
        .arch-node-title {
            font-size: 0.93rem;
            font-weight: 650;
            color: var(--navy-900);
            margin-bottom: 0.28rem;
        }
        .arch-node-desc {
            font-size: 0.82rem;
            color: var(--text-secondary);
            line-height: 1.45;
        }

        /* Botones */
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {
            background: var(--electric-blue) !important;
            border: none !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            letter-spacing: 0.025em;
            border-radius: 7px !important;
            padding: 0.62rem 1.2rem !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {
            background: var(--electric-blue-hover) !important;
        }
        .stButton > button[kind="secondary"] {
            background: var(--surface) !important;
            border: 1px solid #CBD5E1 !important;
            color: var(--navy-900) !important;
            font-weight: 600 !important;
            border-radius: 7px !important;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: var(--electric-blue) !important;
            color: var(--electric-blue) !important;
        }

        [data-testid="stForm"] {
            background: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 1.25rem 1.35rem;
        }

        @media (max-width: 992px) {
            .home-grid { grid-template-columns: 1fr; }
            .crisp-bar { grid-template-columns: repeat(3, 1fr); }
            .arch-flow { grid-template-columns: repeat(2, 1fr); }
        }
        @media (max-width: 768px) {
            .block-container { padding-left: 0.85rem; padding-right: 0.85rem; padding-top: 0.9rem; }
            .page-header, .home-banner { padding: 1.15rem; }
            .page-header h1, .home-banner h1 { font-size: 1.35rem !important; }
            .cnc-frame img { height: 185px; }
            .crisp-bar { grid-template-columns: repeat(2, 1fr); }
            .arch-flow { grid-template-columns: 1fr; }
            .spec-grid { grid-template-columns: repeat(2, 1fr); }
            [data-testid="stForm"] { padding: 0.95rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Renderiza el encabezado institucional en la barra lateral."""
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-code">INDUSTRIAL · PREDICTIVE OPS</div>
            <div class="sidebar-brand-title">Mantenimiento Preventivo</div>
            <div class="sidebar-brand-sub">AI4I 2020 · Random Forest · CRISP-ML(Q)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(badge: str, title: str, subtitle: str, tags: list[str] | None = None) -> None:
    """Renderiza el encabezado sobrio de cada sección."""
    meta_html = ""
    if tags:
        items = "".join(f"<span><strong>{t}</strong></span>" for t in tags)
        meta_html = f'<div class="header-meta">{items}</div>'
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-kicker">{badge}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
            {meta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home_hero(title: str, subtitle: str) -> None:
    """Renderiza la portada principal limpia con la fresadora CNC e información de autoría."""
    b64_img = _load_cnc_image_b64()
    if b64_img:
        media_block = (
            '<div class="cnc-frame">'
            f'<img src="data:image/png;base64,{b64_img}" alt="Maquinaria industrial instrumentada" />'
            '<div class="cnc-caption"><span>Maquinaria industrial · Telemetría operativa</span><span>AI4I 2020</span></div>'
            "</div>"
        )
        grid_open = '<div class="home-grid"><div>'
        grid_close = f"</div>{media_block}</div>"
    else:
        grid_open = "<div>"
        grid_close = "</div>"

    st.markdown(
        f"""
        <div class="home-banner">
            {grid_open}
                <div class="home-kicker">
                    <span class="live-dot"></span>
                    Plataforma de Mantenimiento Predictivo · CRISP-ML(Q)
                </div>
                <h1>{title}</h1>
                <p>{subtitle}</p>
                <div class="home-author-bar">
                    <span><strong>Autor:</strong> Roy Gustavo Narvaez Aruquipa</span>
                    <span><strong>Asignatura:</strong> Tecnologías Emergentes I</span>
                    <span><strong>Modelo:</strong> Random Forest (300 árboles)</span>
                </div>
            {grid_close}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_crisp_stepper(active_phase: int) -> None:
    """Muestra la barra de progreso de las 6 fases CRISP-ML(Q)."""
    items = []
    for num, label in CRISP_PHASES:
        if num < active_phase:
            cls = "crisp-item done"
        elif num == active_phase:
            cls = "crisp-item active"
        else:
            cls = "crisp-item"
        items.append(
            f'<div class="{cls}"><span class="crisp-num">0{num}</span><span>{label}</span></div>'
        )
    st.markdown(f'<div class="crisp-bar">{"".join(items)}</div>', unsafe_allow_html=True)


def render_crisp_q(phase_label: str, quality_statement: str) -> None:
    """Muestra el aseguramiento de calidad (Q) correspondiente a la fase CRISP-ML(Q)."""
    st.markdown(
        f"""
        <div class="crisp-q-box">
            <div class="crisp-q-title">Control de Calidad (Q) · {phase_label}</div>
            <div class="crisp-q-body">{quality_statement}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
