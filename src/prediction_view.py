"""Display regressor outputs cleanly without inventing risk bands or diagnoses."""

import plotly.graph_objects as go
import streamlit as st

from src.form_metadata import DIMENSION_META


TARGETS = tuple(item["key"] for item in DIMENSION_META)


def render_prediction_results(predictions):
    st.markdown("### Hasil Prediksi Tiga Dimensi Burnout")

    if predictions is None:
        st.markdown(
            """
            <div class="empty-result-card">
                <div class="empty-result-icon">📊</div>
                <div>
                    <div style="font-size:1.12rem; font-weight:700; color:#0f172a; margin-bottom:0.25rem;">
                        Belum ada hasil prediksi pada sesi ini
                    </div>
                    <div style="font-size:1rem; line-height:1.55;">
                        Lengkapi seluruh pilihan pada 4 tab di atas (atau klik <strong>Isi Contoh Mahasiswa</strong>),
                        lalu tekan <strong>Jalankan Prediksi Burnout</strong> untuk menampilkan estimasi skor
                        <em>Exhaustion</em>, <em>Cynicism</em>, dan <em>Inefficacy</em>.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    scores = predictions.iloc[0]

    # 3 KPI score cards
    kpi_columns = st.columns(3, gap="medium")
    for column, dim in zip(kpi_columns, DIMENSION_META):
        score_val = float(scores[dim["key"]])
        with column:
            st.markdown(
                f"""
                <div class="result-kpi" style="border-top: 4px solid {dim['color']};">
                    <div class="result-kpi-label" style="color: {dim['color']};">{dim['key']}</div>
                    <div class="result-kpi-sub">{dim['subtitle']}</div>
                    <div class="result-kpi-score">{score_val:.4f}</div>
                    <div class="result-kpi-desc">{dim['description']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### Perbandingan Skor Prediksi")
        x_values = [float(scores[dim["key"]]) for dim in DIMENSION_META]
        max_x = max(x_values) if x_values else 1.0
        axis_max = max(5.0, max_x * 1.18)

        figure = go.Figure(
            go.Bar(
                x=x_values,
                y=[dim["key"] for dim in DIMENSION_META],
                orientation="h",
                marker=dict(
                    color=[dim["color"] for dim in DIMENSION_META],
                    cornerradius=8,
                ),
                text=[f"  {val:.4f}" for val in x_values],
                textposition="outside",
                textfont=dict(size=15, color="#0f172a"),
                cliponaxis=False,
                width=0.52,
                hovertemplate="<b>%{y}</b><br>Skor prediksi: %{x:.4f}<extra></extra>",
            )
        )
        figure.update_layout(
            height=295,
            margin=dict(l=10, r=65, t=12, b=42),
            xaxis_title="Skor Prediksi Model Regresi",
            yaxis_title=None,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans, sans-serif", color="#0f172a", size=15),
        )
        figure.update_xaxes(
            range=[0, axis_max],
            zeroline=True,
            zerolinecolor="#cbd5e1",
            gridcolor="#eef2f6",
            tickfont=dict(color="#64748b", size=14),
        )
        figure.update_yaxes(
            autorange="reversed",
            tickfont=dict(size=15, color="#0f172a"),
        )
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
        st.caption(
            "Catatan: Nilai di atas merupakan skor prediksi numerik hasil regresi TabPFN "
            "untuk keperluan penelitian akademik, bukan diagnosis medis."
        )
