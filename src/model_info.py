"""Model selection hub, algorithm documentation, and variable scale reference page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.classification_inference import (
    ClassificationModelError,
    load_classification_bundle,
)
from src.classification_view import (
    ALGORITHM_MODES,
    render_algorithm_card,
    render_profile_interpretation_card,
)
from src.feature_schema import FEATURE_GROUPS, FEATURE_SCHEMA
from src.form_metadata import DIMENSION_META, FEATURE_UI, describe_feature_scale


def _sync_classification_mode():
    chosen = st.session_state.get("_info_clf_mode_widget")
    if chosen in ALGORITHM_MODES:
        st.session_state["selected_classification_mode"] = chosen


def _go_to_individual_prediction():
    st.session_state["active_page"] = "Prediksi Individu"


def render_model_info():
    """Render Info Model page with classification model selector leading to Prediksi Individu."""
    st.session_state.setdefault("selected_classification_mode", "Random Forest")
    if "_info_clf_mode_widget" not in st.session_state:
        st.session_state["_info_clf_mode_widget"] = st.session_state[
            "selected_classification_mode"
        ]

    # Check classification artifacts gracefully
    class_labels = {}
    clf_load_error = None
    try:
        bundle = load_classification_bundle()
        class_labels = bundle["class_labels"]
    except ClassificationModelError as error:
        clf_load_error = str(error)
    except Exception as error:
        clf_load_error = str(error)

    # --- Section 1: Interactive Model Selection Hub ---
    st.markdown("### 1. Pilih Model untuk Prediksi Individu")
    with st.container(border=True):
        reg_col, clf_col = st.columns([1.0, 1.45], gap="large")
        with reg_col:
            st.markdown(
                """
                <div class="spec-card" style="border-top:4px solid #0f766e; background:#f8fafc;">
                    <div class="spec-kicker">Model Regresi · Aktif Otomatis</div>
                    <div class="spec-value">TabPFN Regressor 3.5</div>
                    <div class="spec-note">
                        Memperkirakan skor kontinu 3 dimensi burnout (<strong>Exhaustion</strong>,
                        <strong>Cynicism</strong>, <strong>Inefficacy</strong>) dari 28 variabel input.
                        Dipilih berdasarkan evaluasi five-fold cross-validation dan dijalankan di CPU.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with clf_col:
            st.markdown("#### Pilih Model Klasifikasi Profil Burnout")
            st.caption(
                "Pilih algoritma klasifikasi yang akan dijalankan bersama model regresi TabPFN "
                "pada halaman Prediksi Individu."
            )
            st.segmented_control(
                "Pilihan model klasifikasi",
                options=list(ALGORITHM_MODES),
                key="_info_clf_mode_widget",
                on_change=_sync_classification_mode,
                width="stretch",
                label_visibility="collapsed",
            )
            active_mode = st.session_state["selected_classification_mode"]
            if clf_load_error:
                st.error(
                    f"Model klasifikasi belum dapat dimuat: {clf_load_error}"
                )
            else:
                st.success(
                    f"Konfigurasi aktif: **Regresi TabPFN 3.5** + **Klasifikasi {active_mode}**."
                )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Algorithm explanation card(s) for the chosen classification model
    active_mode = st.session_state["selected_classification_mode"]
    if active_mode == "Bandingkan Kedua Model":
        alg_left, alg_right = st.columns(2, gap="large")
        with alg_left:
            render_algorithm_card("Random Forest")
        with alg_right:
            render_algorithm_card("Logistic Regression")
    else:
        render_algorithm_card(active_mode)

    st.caption(
        "Catatan evaluasi: Angka CV F1-Macro, Test F1-Macro, dan Test Accuracy di atas "
        "merupakan hasil eksperimen evaluasi sebelumnya pada data testing, bukan hasil "
        "evaluasi ulang setelah model final dilatih menggunakan seluruh dataset."
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    cta_left, cta_right = st.columns([2.2, 1.3], gap="medium", vertical_alignment="center")
    with cta_left:
        st.markdown(
            f"Siap menjalankan **Regresi TabPFN 3.5** dan **Klasifikasi ({active_mode})** "
            "dengan satu kali pengisian 28 variabel?"
        )
    with cta_right:
        st.button(
            "Lanjut ke Prediksi Individu →",
            type="primary",
            width="stretch",
            on_click=_go_to_individual_prediction,
            key="go_to_prediksi_btn",
        )

    # --- Section 2: Overview Specs ---
    st.markdown("<div style='height:1.15rem'></div>", unsafe_allow_html=True)
    st.markdown("### 2. Ringkasan Arsitektur Penelitian")
    spec_cols = st.columns(4, gap="medium")
    specs = (
        ("Regresi", "TabPFN 3.5", "Tiga regressor terlatih dimuat dari models/ dan dijalankan di CPU."),
        ("Klasifikasi", "RF & LogReg", "Pipeline lengkap (IQRWinsorizer + StandardScaler + Classifier) dari Joblib."),
        ("Fitur Input", "28 Variabel", "Faktor akademik, psikologis, gaya hidup, dan personal (tanpa item target)."),
        ("Output", "3 Dimensi + 3 Profil", "Skor kontinu 3 dimensi burnout serta estimasi 3 profil GMM beserta probabilitas."),
    )
    for col, (kicker, value, note) in zip(spec_cols, specs):
        with col:
            st.markdown(
                f"""
                <div class="spec-card">
                    <div class="spec-kicker">{kicker}</div>
                    <div class="spec-value">{value}</div>
                    <div class="spec-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --- Section 3: Regression Dimensions & GMM Profiles ---
    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    st.markdown("### 3. Tiga Dimensi Regresi Burnout")
    target_columns = st.columns(3, gap="medium")
    for column, dim in zip(target_columns, DIMENSION_META):
        with column:
            st.markdown(
                f"""
                <div class="result-kpi" style="border-top: 4px solid {dim['color']};">
                    <div class="result-kpi-label" style="color: {dim['color']};">{dim['key']}</div>
                    <div class="result-kpi-sub" style="font-weight:700; color:#0f172a;">{dim['subtitle']}</div>
                    <div class="result-kpi-desc">{dim['description']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    st.markdown("### 4. Tiga Profil Klasifikasi Burnout (GMM)")
    profile_cols = st.columns(3, gap="medium")
    for col_box, cid in zip(profile_cols, (0, 1, 2)):
        with col_box:
            render_profile_interpretation_card(cid, class_labels)

    # --- Section 4: 28 Variables Reference ---
    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    with st.expander("Lihat Referensi Lengkap 28 Variabel Prediktor & Penjelasan Skala", expanded=False):
        rows = []
        idx = 1
        for group in FEATURE_GROUPS:
            for col, label in group["features"]:
                ui = FEATURE_UI.get(col, {})
                rows.append(
                    {
                        "No": idx,
                        "Kelompok": group["name"],
                        "Variabel": ui.get("label", label),
                        "Kolom Model": col,
                        "Skala / Rentang": describe_feature_scale(col, FEATURE_SCHEMA[col]),
                        "Penjelasan": ui.get("question", ""),
                    }
                )
                idx += 1
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=460)

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    st.info(
        "Hasil aplikasi merupakan estimasi model untuk keperluan penelitian akademik. Hasil ini "
        "**bukan diagnosis medis**, tidak menyatakan mahasiswa pasti mengalami burnout, dan "
        "tidak menggantikan penilaian tenaga profesional."
    )
