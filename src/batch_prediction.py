"""In-memory CSV validation and batch prediction page."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.feature_schema import (
    FEATURE_COLUMNS,
    FEATURE_GROUPS,
    FEATURE_SCHEMA,
    is_feature_schema_verified,
)
from src.form_metadata import DIMENSION_META, FEATURE_UI, describe_feature_scale
from src.inference import predict_outcomes
from src.schema_validation import (
    FeatureValidationError,
    order_feature_columns,
    validate_feature_frame,
)


def _template_csv_bytes():
    sample_row = {col: FEATURE_UI[col]["sample"] for col in FEATURE_COLUMNS}
    template_frame = pd.DataFrame([sample_row], columns=list(FEATURE_COLUMNS))
    return template_frame.to_csv(index=False).encode("utf-8-sig")


def render_batch_prediction():
    left_col, right_col = st.columns([1.45, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown("#### Unggah File Dataset CSV")
            st.caption(
                "Unggah CSV berisi tepat 28 kolom fitur. File diproses langsung di memori "
                "selama sesi berjalan dan tidak disimpan oleh aplikasi."
            )
            uploaded_file = st.file_uploader(
                "Pilih file CSV mahasiswa",
                type=["csv"],
                accept_multiple_files=False,
                key="batch_csv_upload",
            )

    with right_col:
        with st.container(border=True):
            st.markdown("#### Template & Format Kolom")
            st.caption(
                "Gunakan template berikut agar nama 28 kolom, format kategori, dan rentang nilai "
                "sesuai dengan skema model TabPFN."
            )
            st.download_button(
                "⬇ Unduh Template CSV (1 Baris Contoh)",
                data=_template_csv_bytes(),
                file_name="template_burnout_insight_28_fitur.csv",
                mime="text/csv",
                width="stretch",
            )

    with st.expander("Lihat daftar lengkap 28 kolom wajib & rentang valid", expanded=False):
        rows = []
        for group in FEATURE_GROUPS:
            for col, label in group["features"]:
                rows.append(
                    {
                        "Kelompok": group["name"],
                        "Nama Kolom CSV": col,
                        "Label": label,
                        "Skala / Rentang Valid": describe_feature_scale(
                            col, FEATURE_SCHEMA[col]
                        ),
                    }
                )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if uploaded_file is None:
        return

    try:
        uploaded_frame = pd.read_csv(uploaded_file)
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        st.error(f"CSV tidak dapat dibaca: {error}")
        return

    try:
        ordered_features = order_feature_columns(uploaded_frame)
    except FeatureValidationError as error:
        st.error(str(error))
        return

    st.success(
        f"Struktur kolom valid: {len(FEATURE_COLUMNS)} fitur, "
        f"{len(ordered_features)} baris mahasiswa. Urutan kolom telah disesuaikan dengan model."
    )

    if not is_feature_schema_verified():
        st.warning(
            "Pemeriksaan tipe data dan kategori belum dapat dilakukan karena "
            "skema training belum diverifikasi. Prediksi massal belum dijalankan."
        )
        return

    try:
        validated_features = validate_feature_frame(ordered_features)
    except FeatureValidationError as error:
        st.error(str(error))
        return

    try:
        with st.spinner("Menjalankan tiga model TabPFN di CPU..."):
            predictions = predict_outcomes(validated_features)
    except Exception as error:  # Surface load/inference errors in the app.
        st.error(f"Prediksi gagal dijalankan: {error}")
        return

    output_frame = validated_features.copy()
    for dim in DIMENSION_META:
        target = dim["key"]
        output_frame[f"Prediksi_{target}"] = predictions[target].to_numpy()

    st.markdown("### Ringkasan Hasil Prediksi Massal")
    summary_cols = st.columns(4, gap="medium")
    with summary_cols[0]:
        st.markdown(
            f"""
            <div class="spec-card">
                <div class="spec-kicker">Jumlah Data</div>
                <div class="spec-value">{len(output_frame)} Mahasiswa</div>
                <div class="spec-note">Berhasil divalidasi dan diprediksi.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    for col_box, dim in zip(summary_cols[1:], DIMENSION_META):
        mean_val = float(predictions[dim["key"]].mean())
        with col_box:
            st.markdown(
                f"""
                <div class="spec-card" style="border-top: 3px solid {dim['color']};">
                    <div class="spec-kicker" style="color:{dim['color']};">Rata-rata {dim['key']}</div>
                    <div class="spec-value">{mean_val:.4f}</div>
                    <div class="spec-note">Rentang: {float(predictions[dim['key']].min()):.3f} – {float(predictions[dim['key']].max()):.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### Distribusi Skor Prediksi")
        fig = go.Figure()
        for dim in DIMENSION_META:
            fig.add_trace(
                go.Box(
                    y=predictions[dim["key"]],
                    name=dim["key"],
                    marker_color=dim["color"],
                    boxmean=True,
                )
            )
        fig.update_layout(
            height=315,
            margin=dict(l=10, r=15, t=12, b=32),
            yaxis_title="Skor Prediksi",
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans, sans-serif", color="#0f172a", size=14),
        )
        fig.update_yaxes(gridcolor="#eef2f6")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with st.container(border=True):
        st.markdown("#### Tabel Hasil Lengkap")
        st.dataframe(output_frame, width="stretch", hide_index=True)
        st.download_button(
            "⬇ Unduh CSV Hasil Prediksi",
            data=output_frame.to_csv(index=False).encode("utf-8-sig"),
            file_name="burnout_insight_hasil_prediksi.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
        st.caption("Prediksi penelitian, bukan diagnosis medis.")
