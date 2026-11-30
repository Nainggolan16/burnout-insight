import streamlit as st

from src.batch_prediction import render_batch_prediction
from src.classification_inference import (
    ClassificationModelError,
    predict_burnout_profile,
)
from src.classification_view import render_classification_results
from src.individual_form import render_individual_form
from src.inference import predict_outcomes
from src.model_info import render_model_info
from src.prediction_view import render_prediction_results


st.set_page_config(
    page_title="Burnout Insight",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --navy: #0f213d;
            --navy-deep: #091529;
            --teal: #0f766e;
            --teal-bright: #14b8a6;
            --teal-soft: #f0fdfa;
            --ink: #0f172a;
            --slate: #475569;
            --muted: #64748b;
            --border: #e2e8f0;
            --surface: #ffffff;
            --canvas: #f4f7fb;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at top right, #e8f5f3 0%, var(--canvas) 38%, var(--canvas) 100%);
        }

        [data-testid="stHeader"] {
            background: transparent;
            height: 2.5rem;
        }

        [data-testid="stToolbar"] {
            right: 1rem;
        }

        [data-testid="stMainBlockContainer"],
        .block-container {
            max-width: 100% !important;
            width: 100% !important;
            padding-top: 1.4rem !important;
            padding-bottom: 3.5rem !important;
            padding-left: 1.85rem !important;
            padding-right: 1.85rem !important;
        }

        /* ---- Sidebar ---- */
        [data-testid="stSidebar"] {
            min-width: 280px !important;
            max-width: 300px !important;
            background: linear-gradient(180deg, #091529 0%, #0f2240 60%, #102a46 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        [data-testid="stSidebar"] * {
            color: #e2eaf4;
        }

        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #7e95b5 !important;
            font-size: 0.84rem !important;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }

        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: 0.45rem;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            padding: 0.82rem 0.95rem;
            border: 1px solid transparent;
            border-radius: 0.8rem;
            transition: all 160ms ease;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label p {
            font-size: 1.05rem !important;
            line-height: 1.35 !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: rgba(255, 255, 255, 0.07);
            border-color: rgba(255, 255, 255, 0.08);
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(90deg, rgba(20, 184, 166, 0.24) 0%, rgba(20, 184, 166, 0.10) 100%);
            border-color: rgba(45, 212, 191, 0.35);
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
            color: #ffffff !important;
            font-weight: 700;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) > div:first-child {
            background-color: #2dd4bf !important;
            border-color: #2dd4bf !important;
        }

        .brand-mark {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            padding: 0.3rem 0 0.55rem;
        }

        .brand-icon {
            display: grid;
            width: 3rem;
            height: 3rem;
            place-items: center;
            border-radius: 0.9rem;
            background: linear-gradient(135deg, #14b8a6 0%, #0f766e 100%);
            box-shadow: 0 8px 20px rgba(20, 184, 166, 0.28);
            flex-shrink: 0;
        }

        .brand-name {
            color: #ffffff !important;
            font-size: 1.28rem;
            font-weight: 800;
            letter-spacing: -0.01em;
            line-height: 1.2;
        }

        .brand-caption {
            margin-top: 0.18rem;
            color: #9bb0ca !important;
            font-size: 0.92rem;
            line-height: 1.48;
        }

        .sidebar-meta-card {
            margin-top: 0.9rem;
            padding: 1.05rem 1.1rem;
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 0.9rem;
            background: rgba(255, 255, 255, 0.04);
        }

        .sidebar-meta-title {
            color: #5eead4 !important;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }

        .sidebar-meta-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.36rem 0;
            font-size: 0.94rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        }

        .sidebar-meta-row:last-child {
            border-bottom: none;
        }

        .sidebar-meta-key {
            color: #9bb0ca !important;
        }

        .sidebar-meta-val {
            color: #f8fafc !important;
            font-weight: 600;
        }

        /* ---- Hero Banner ---- */
        .hero-panel {
            position: relative;
            overflow: hidden;
            padding: 2rem 2.35rem;
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 1.3rem;
            background: linear-gradient(122deg, #0c1f3d 0%, #123756 58%, #0f6b6c 100%);
            box-shadow: 0 18px 38px rgba(12, 31, 61, 0.13);
            margin-bottom: 1.4rem;
        }

        .hero-panel::after {
            position: absolute;
            top: -4.5rem;
            right: -2.5rem;
            width: 18rem;
            height: 18rem;
            border: 1px solid rgba(255, 255, 255, 0.11);
            border-radius: 50%;
            box-shadow: 0 0 0 2.6rem rgba(255, 255, 255, 0.035),
                        0 0 0 5.2rem rgba(255, 255, 255, 0.02);
            content: "";
            pointer-events: none;
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.38rem 0.85rem;
            border-radius: 999px;
            background: rgba(94, 234, 212, 0.14);
            border: 1px solid rgba(94, 234, 212, 0.28);
            color: #99f6e4;
            font-size: 0.84rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin-bottom: 0.85rem;
        }

        .hero-title {
            max-width: 64rem;
            margin: 0;
            color: #ffffff !important;
            font-size: clamp(1.9rem, 2.7vw, 2.6rem);
            font-weight: 800;
            line-height: 1.2;
            letter-spacing: -0.025em;
        }

        .hero-copy {
            max-width: 64rem;
            margin: 0.7rem 0 0;
            color: #d6e6f5;
            font-size: 1.12rem;
            line-height: 1.65;
        }

        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin-top: 1.2rem;
        }

        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.42rem 0.95rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.16);
            color: #f1f5f9;
            font-size: 0.92rem;
            font-weight: 600;
        }

        .hero-pill-dot {
            width: 0.52rem;
            height: 0.52rem;
            border-radius: 50%;
            display: inline-block;
        }

        /* ---- Progress & Section Cards ---- */
        .progress-card {
            padding: 1.25rem 1.45rem;
            border: 1px solid var(--border);
            border-radius: 1.05rem;
            background: var(--surface);
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }

        .progress-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.65rem;
        }

        .progress-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: var(--ink);
        }

        .progress-count {
            font-size: 1.04rem;
            font-weight: 700;
            color: var(--teal);
        }

        .progress-track {
            width: 100%;
            height: 0.65rem;
            border-radius: 999px;
            background: #e2e8f0;
            overflow: hidden;
            margin-bottom: 0.9rem;
        }

        .progress-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #0f766e 0%, #14b8a6 100%);
            transition: width 220ms ease;
        }

        .group-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }

        .group-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.38rem 0.9rem;
            border-radius: 999px;
            font-size: 0.92rem;
            font-weight: 600;
            border: 1px solid #e2e8f0;
            background: #f8fafc;
            color: #475569;
        }

        .group-chip.complete {
            border-color: #99f6e4;
            background: #f0fdfa;
            color: #0f766e;
        }

        .likert-guide-strip {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            padding: 0.95rem 1.25rem;
            border-radius: 0.95rem;
            border: 1px solid #ccebe6;
            background: #f0fdfa;
            color: #134e4a;
            font-size: 1.02rem;
            line-height: 1.55;
            margin-bottom: 1.1rem;
        }

        .section-intro {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            padding: 0.55rem 0 0.95rem;
            border-bottom: 1px solid #e6edf5;
            margin-bottom: 1.1rem;
        }

        .section-intro-title {
            font-size: 1.42rem;
            font-weight: 800;
            color: var(--ink);
            margin: 0;
        }

        .section-intro-sub {
            font-size: 1.04rem;
            color: var(--muted);
            margin: 0.25rem 0 0;
        }

        /* ---- Question Item Cards ---- */
        .q-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.85rem;
            margin-bottom: 0.28rem;
        }

        .q-title-wrap {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            flex-wrap: wrap;
        }

        .q-index {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 1.95rem;
            height: 1.95rem;
            padding: 0 0.42rem;
            border-radius: 0.52rem;
            background: #eff6ff;
            color: #1d4ed8;
            font-size: 0.88rem;
            font-weight: 700;
        }

        .q-title {
            font-size: 1.18rem;
            font-weight: 700;
            color: var(--ink);
        }

        .q-status {
            font-size: 0.88rem;
            font-weight: 700;
            padding: 0.28rem 0.82rem;
            border-radius: 999px;
            white-space: nowrap;
        }

        .q-status.done {
            background: #f0fdfa;
            color: #0f766e;
            border: 1px solid #99f6e4;
        }

        .q-status.pending {
            background: #fffbeb;
            color: #b45309;
            border: 1px solid #fde68a;
        }

        .q-desc {
            font-size: 1.02rem;
            color: var(--slate);
            line-height: 1.55;
            margin: 0.25rem 0 0.65rem 0;
        }

        .q-anchors {
            display: flex;
            justify-content: space-between;
            font-size: 0.9rem;
            font-weight: 600;
            color: #64748b;
            margin-top: 0.35rem;
        }

        /* ---- Styled Streamlit Tabs ---- */
        [data-testid="stTabs"] [data-baseweb="tab-list"],
        [data-baseweb="tab-list"] {
            background: #e8eff7 !important;
            padding: 0.4rem !important;
            border-radius: 1rem !important;
            gap: 0.4rem !important;
            border: 1px solid #d7e2ef !important;
        }

        [data-testid="stTabs"] [data-baseweb="tab"],
        [data-testid="stTab"] {
            flex: 1 1 0 !important;
            justify-content: center !important;
            height: auto !important;
            padding: 0.78rem 1.2rem !important;
            border-radius: 0.75rem !important;
            color: #475569 !important;
            transition: all 150ms ease !important;
        }

        [data-testid="stTabs"] [data-baseweb="tab"] p,
        [data-testid="stTab"] p {
            font-size: 1.06rem !important;
            font-weight: 700 !important;
            margin: 0 !important;
        }

        [data-testid="stTabs"] [data-baseweb="tab"]:hover,
        [data-testid="stTab"]:hover {
            color: var(--ink) !important;
            background: rgba(255, 255, 255, 0.6) !important;
        }

        [data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"],
        [data-testid="stTab"][aria-selected="true"] {
            background: #ffffff !important;
            color: var(--teal) !important;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.09) !important;
        }

        [data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] p,
        [data-testid="stTab"][aria-selected="true"] p {
            color: var(--teal) !important;
        }

        [data-baseweb="tab-highlight"],
        [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* ---- Styled Containers & Cards ---- */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface);
            border: 1px solid var(--border) !important;
            border-radius: 1.05rem !important;
            box-shadow: 0 3px 14px rgba(15, 23, 42, 0.035);
            padding: 0.35rem 0.25rem;
        }

        /* ---- Segmented Control (Likert & Choices) ---- */
        [data-testid="stButtonGroup"] {
            width: 100%;
        }

        [data-testid="stButtonGroup"] button {
            border-radius: 0.7rem !important;
            padding: 0.68rem 0.75rem !important;
            min-height: 3.15rem !important;
            white-space: normal !important;
            line-height: 1.3 !important;
            text-align: center !important;
            transition: all 140ms ease !important;
            border-color: #d6e0ec !important;
        }

        [data-testid="stButtonGroup"] button,
        [data-testid="stButtonGroup"] button p {
            font-size: 0.98rem !important;
            font-weight: 600 !important;
        }

        [data-testid="stButtonGroup"] button:hover {
            border-color: #14b8a6 !important;
            background: #f0fdfa !important;
            color: #0f766e !important;
        }

        [data-testid="stButtonGroup"] button:hover p {
            color: #0f766e !important;
        }

        [data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"],
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
        [data-testid="stButtonGroup"] button[aria-pressed="true"] {
            background: linear-gradient(135deg, #0f766e 0%, #0d9488 100%) !important;
            border-color: #0f766e !important;
            color: #ffffff !important;
            box-shadow: 0 4px 14px rgba(15, 118, 110, 0.26) !important;
        }

        [data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"] p,
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] p,
        [data-testid="stButtonGroup"] button[aria-pressed="true"] p {
            color: #ffffff !important;
            font-weight: 700 !important;
        }

        /* ---- Primary & Secondary Buttons ---- */
        [data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #0f766e 0%, #0d9488 100%) !important;
            border: none !important;
            border-radius: 0.85rem !important;
            padding: 0.82rem 1.5rem !important;
            min-height: 3.2rem !important;
            box-shadow: 0 10px 24px rgba(15, 118, 110, 0.24) !important;
            transition: transform 140ms ease, box-shadow 140ms ease !important;
        }

        [data-testid="stBaseButton-primary"] p {
            font-size: 1.08rem !important;
            font-weight: 700 !important;
            color: #ffffff !important;
        }

        [data-testid="stBaseButton-primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 14px 28px rgba(15, 118, 110, 0.30) !important;
        }

        [data-testid="stBaseButton-secondary"] {
            border-radius: 0.8rem !important;
            border-color: #cbd5e1 !important;
            padding: 0.68rem 1.1rem !important;
            min-height: 2.95rem !important;
            color: #334155 !important;
            background: #ffffff !important;
        }

        [data-testid="stBaseButton-secondary"] p {
            font-size: 1rem !important;
            font-weight: 600 !important;
        }

        [data-testid="stBaseButton-secondary"]:hover {
            border-color: #0f766e !important;
            color: #0f766e !important;
            background: #f0fdfa !important;
        }

        [data-testid="stBaseButton-secondary"]:hover p {
            color: #0f766e !important;
        }

        /* ---- Sliders & General Typography ---- */
        [data-testid="stSlider"] [data-testid="stSliderThumbValue"],
        [data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
        [data-testid="stSlider"] [data-testid="stSliderTickBarMax"] {
            font-size: 0.96rem !important;
            font-weight: 600 !important;
        }

        [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] li {
            font-size: 1.04rem;
            line-height: 1.6;
        }

        [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
            font-size: 0.92rem !important;
            color: var(--muted);
        }

        /* ---- Result Cards ---- */
        .result-kpi {
            padding: 1.4rem 1.5rem;
            border-radius: 1.05rem;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
            height: 100%;
        }

        .result-kpi-label {
            font-size: 0.92rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }

        .result-kpi-sub {
            font-size: 0.98rem;
            color: var(--muted);
            margin-bottom: 0.7rem;
        }

        .result-kpi-score {
            font-size: 2.6rem;
            font-weight: 800;
            color: var(--ink);
            letter-spacing: -0.03em;
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.65rem;
        }

        .result-kpi-desc {
            font-size: 0.96rem;
            color: var(--slate);
            line-height: 1.55;
        }

        .empty-result-card {
            display: flex;
            align-items: center;
            gap: 1.15rem;
            padding: 1.4rem 1.55rem;
            border-radius: 1.05rem;
            border: 1px dashed #cbd5e1;
            background: #f8fafc;
            color: #475569;
        }

        .empty-result-icon {
            width: 3.2rem;
            height: 3.2rem;
            border-radius: 0.9rem;
            background: #e6f6f4;
            color: #0f766e;
            display: grid;
            place-items: center;
            font-size: 1.5rem;
            flex-shrink: 0;
        }

        .spec-card {
            padding: 1.35rem 1.45rem;
            border-radius: 1.05rem;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
            height: 100%;
        }

        .spec-kicker {
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #0f766e;
            margin-bottom: 0.4rem;
        }

        .spec-value {
            font-size: 1.45rem;
            font-weight: 800;
            color: var(--ink);
            margin-bottom: 0.35rem;
        }

        .spec-note {
            font-size: 0.96rem;
            color: var(--muted);
            line-height: 1.55;
        }

        h1, h2, h3, h4 {
            color: var(--ink);
            letter-spacing: -0.02em;
        }

        [data-testid="stMain"] h3 {
            font-size: 1.5rem !important;
        }

        [data-testid="stMain"] h4 {
            font-size: 1.24rem !important;
        }

        [data-testid="stCaptionContainer"] {
            color: var(--muted);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


st.session_state.setdefault("active_page", "Info Model")
st.session_state.setdefault("selected_classification_mode", "Random Forest")


def _go_to_model_info():
    st.session_state["active_page"] = "Info Model"


with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark">
            <div class="brand-icon">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/>
                    <path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/>
                    <path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/>
                </svg>
            </div>
            <div>
                <div class="brand-name">Burnout Insight</div>
                <div class="brand-caption">Student Burnout Prediction</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    st.caption("NAVIGASI")
    selected_page = st.radio(
        "Navigasi aplikasi",
        [
            "Info Model",
            "Prediksi Individu",
            "Unggah CSV (Massal)",
        ],
        key="active_page",
        label_visibility="collapsed",
    )
    active_clf_mode = st.session_state["selected_classification_mode"]
    st.markdown(
        f"""
        <div class="sidebar-meta-card">
            <div class="sidebar-meta-title">Model Aktif</div>
            <div class="sidebar-meta-row">
                <span class="sidebar-meta-key">Regresi</span>
                <span class="sidebar-meta-val">TabPFN 3.5</span>
            </div>
            <div class="sidebar-meta-row">
                <span class="sidebar-meta-key">Klasifikasi</span>
                <span class="sidebar-meta-val">{active_clf_mode}</span>
            </div>
            <div class="sidebar-meta-row">
                <span class="sidebar-meta-key">Variabel Input</span>
                <span class="sidebar-meta-val">28 Fitur</span>
            </div>
            <div class="sidebar-meta-row">
                <span class="sidebar-meta-key">Output</span>
                <span class="sidebar-meta-val">3 Dimensi &amp; 3 Profil</span>
            </div>
        </div>
        <div class="brand-caption" style="margin-top:0.85rem;">
            Aplikasi pendukung penelitian akademik. Bukan alat diagnosis medis.
        </div>
        """,
        unsafe_allow_html=True,
    )


if selected_page == "Prediksi Individu":
    active_clf_mode = st.session_state["selected_classification_mode"]
    st.markdown(
        f"""
        <section class="hero-panel">
            <div class="hero-badge">Universitas Kristen Satya Wacana · Research Tool</div>
            <h1 class="hero-title">Prediksi &amp; Klasifikasi Burnout Mahasiswa</h1>
            <p class="hero-copy">
                Isi kuesioner 28 variabel akademik, psikologis, gaya hidup, dan personal satu kali
                untuk memperkirakan tiga dimensi burnout (regresi TabPFN) sekaligus klasifikasi profil burnout.
            </p>
            <div class="hero-pills">
                <span class="hero-pill"><span class="hero-pill-dot" style="background:#2dd4bf;"></span>Regresi: TabPFN 3.5</span>
                <span class="hero-pill"><span class="hero-pill-dot" style="background:#60a5fa;"></span>Klasifikasi: {active_clf_mode}</span>
                <span class="hero-pill">28 Variabel Terverifikasi</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        cfg_left, cfg_right = st.columns([2.8, 1.15], gap="medium", vertical_alignment="center")
        with cfg_left:
            st.markdown(
                f"**Konfigurasi Model Aktif:** Regresi `TabPFN 3.5` (3 dimensi) &nbsp;+&nbsp; "
                f"Klasifikasi `{active_clf_mode}` (3 profil GMM)."
            )
            st.caption(
                "Ingin melihat detail algoritma atau mengganti model klasifikasi? Pilih di halaman Info Model."
            )
        with cfg_right:
            st.button(
                "⚙ Ubah Model di Info Model",
                width="stretch",
                on_click=_go_to_model_info,
                key="switch_model_from_pred_btn",
            )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    submitted_features = render_individual_form(
        submit_label="Jalankan Prediksi & Klasifikasi",
        ready_message=(
            "**Semua 28 variabel sudah lengkap.** Klik tombol di samping untuk menjalankan "
            f"**Regresi TabPFN 3.5** dan **Klasifikasi ({active_clf_mode})** sekaligus."
        ),
        submit_key="unified_prediction_submit_btn",
    )

    if submitted_features is not None:
        reg_ok = False
        clf_ok = False
        with st.spinner("Menjalankan model Regresi TabPFN dan Klasifikasi Profil Burnout..."):
            try:
                st.session_state["last_individual_prediction"] = predict_outcomes(
                    submitted_features
                )
                reg_ok = True
            except Exception as error:
                st.error(f"Prediksi regresi TabPFN gagal dijalankan: {error}")

            try:
                st.session_state["last_classification_result"] = predict_burnout_profile(
                    submitted_features, mode=active_clf_mode
                )
                clf_ok = True
            except ClassificationModelError as error:
                st.error(f"Klasifikasi profil burnout tidak dapat dijalankan: {error}")
            except Exception as error:
                st.error(f"Klasifikasi profil burnout gagal dijalankan: {error}")

        if reg_ok and clf_ok:
            st.toast("Prediksi regresi & klasifikasi profil berhasil dihitung!", icon="✅")
        elif reg_ok or clf_ok:
            st.toast("Sebagian prediksi selesai dijalankan.", icon="⚠️")

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)
    render_prediction_results(st.session_state.get("last_individual_prediction"))

    st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)
    st.divider()
    render_classification_results(
        st.session_state.get("last_classification_result"),
        active_mode=active_clf_mode,
    )

elif selected_page == "Unggah CSV (Massal)":
    st.markdown(
        """
        <section class="hero-panel">
            <div class="hero-badge">Batch Processing · In-Memory</div>
            <h1 class="hero-title">Prediksi Burnout Massal via CSV</h1>
            <p class="hero-copy">
                Unggah dataset berisi 28 kolom fitur mahasiswa untuk menjalankan prediksi
                serentak. Seluruh data diproses langsung di memori dan tidak disimpan.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    render_batch_prediction()

elif selected_page == "Info Model":
    st.markdown(
        """
        <section class="hero-panel">
            <div class="hero-badge">Universitas Kristen Satya Wacana · Model Hub</div>
            <h1 class="hero-title">Info Model &amp; Pemilihan Algoritma</h1>
            <p class="hero-copy">
                Pelajari karakteristik model regresi TabPFN 3.5 dan klasifikasi profil burnout
                (Random Forest &amp; Logistic Regression), lalu pilih model sebelum menuju halaman prediksi individu.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    render_model_info()
