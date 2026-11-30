"""Reusable UI components for Klasifikasi Profil Burnout Mahasiswa."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ALGORITHM_MODES = (
    "Random Forest",
    "Logistic Regression",
    "Bandingkan Kedua Model",
)

ALGORITHM_INFO = {
    "Random Forest": {
        "badge": "Ensemble Learning · Non-Linear",
        "accent": "#0f766e",
        "description": (
            "Random Forest merupakan algoritma ensemble learning yang menggabungkan "
            "banyak decision tree untuk menghasilkan prediksi klasifikasi."
        ),
        "strengths": (
            "Mampu menangkap hubungan nonlinear.",
            "Dapat mengenali pola interaksi antarvariabel.",
            "Relatif fleksibel terhadap berbagai jenis pola data.",
        ),
        "weaknesses": (
            "Interpretasi proses pengambilan keputusan lebih kompleks.",
            "Membutuhkan sumber daya lebih besar dibandingkan model linear sederhana.",
        ),
        "metrics": (
            ("CV F1-Macro", "0,674"),
            ("Test F1-Macro", "0,650"),
            ("Test Accuracy", "0,750"),
        ),
    },
    "Logistic Regression": {
        "badge": "Linear Probabilistic Model",
        "accent": "#2563eb",
        "description": (
            "Logistic Regression merupakan algoritma klasifikasi yang menghitung "
            "probabilitas suatu observasi termasuk ke dalam kelas tertentu berdasarkan "
            "kombinasi variabel prediktor."
        ),
        "strengths": (
            "Relatif mudah diinterpretasikan.",
            "Model lebih sederhana.",
            "Dapat menghasilkan probabilitas untuk setiap kelas.",
        ),
        "weaknesses": (
            "Hubungan yang dimodelkan bersifat linear pada ruang log-odds.",
            "Dapat kurang optimal dalam menangkap hubungan nonlinear yang kompleks tanpa rekayasa fitur.",
        ),
        "metrics": (
            ("CV F1-Macro", "0,660"),
            ("Test F1-Macro", "0,705"),
            ("Test Accuracy", "0,767"),
        ),
    },
}

# GMM profile definitions from the training experiment.
# Display names dynamically incorporate `class_labels` from classification_metadata.json.
PROFILE_DETAILS = {
    0: {
        "code": "Profile 0",
        "fallback_name": "Low Burnout Profile",
        "color": "#0f766e",
        "soft_bg": "#f0fdfa",
        "border": "#99f6e4",
        "exhaustion": "2,33",
        "cynicism": "2,07",
        "inefficacy": "1,74",
        "respondents": 121,
        "interpretation": (
            "Memiliki rata-rata skor relatif rendah pada ketiga dimensi burnout "
            "(Exhaustion, Cynicism, dan Inefficacy)."
        ),
    },
    1: {
        "code": "Profile 1",
        "fallback_name": "Moderate Burnout Profile",
        "color": "#d97706",
        "soft_bg": "#fffbeb",
        "border": "#fde68a",
        "exhaustion": "3,19",
        "cynicism": "2,87",
        "inefficacy": "2,89",
        "respondents": 85,
        "interpretation": (
            "Memiliki skor yang lebih tinggi dan relatif seimbang pada ketiga "
            "dimensi burnout."
        ),
    },
    2: {
        "code": "Profile 2",
        "fallback_name": "Exhaustion-Dominant Profile",
        "color": "#dc2626",
        "soft_bg": "#fef2f2",
        "border": "#fecaca",
        "exhaustion": "4,36",
        "cynicism": "2,85",
        "inefficacy": "3,15",
        "respondents": 34,
        "interpretation": (
            "Memiliki skor Exhaustion yang jauh lebih tinggi dibandingkan "
            "dimensi Cynicism dan Inefficacy."
        ),
    },
}


def _flat_html(html: str) -> str:
    """Strip leading indentation per line so Markdown never turns tags into code blocks."""
    return "\n".join(line.strip() for line in html.splitlines() if line.strip())


def profile_display_name(class_id: int, class_labels: dict[int, str]) -> str:
    detail = PROFILE_DETAILS.get(class_id, {})
    meta_name = class_labels.get(class_id)
    fallback = detail.get("fallback_name", f"Profile {class_id}")
    if meta_name and meta_name.lower() != fallback.lower():
        return f"{fallback} ({meta_name})"
    return meta_name or fallback


def profile_short_name(class_id: int, class_labels: dict[int, str]) -> str:
    detail = PROFILE_DETAILS.get(class_id, {})
    return detail.get("fallback_name") or class_labels.get(class_id, f"Profile {class_id}")


def render_algorithm_card(algorithm_name: str):
    """Render an algorithm explanation card with strengths, weaknesses, and prior metrics."""
    info = ALGORITHM_INFO[algorithm_name]
    strengths_html = "".join(f"<li>{item}</li>" for item in info["strengths"])
    weaknesses_html = "".join(f"<li>{item}</li>" for item in info["weaknesses"])
    metrics_html = "".join(
        f'<div style="flex:1; min-width:110px; padding:0.7rem 0.8rem; border-radius:0.75rem; '
        f'background:#f8fafc; border:1px solid #e2e8f0; text-align:center;">'
        f'<div style="font-size:0.78rem; font-weight:700; color:#64748b; text-transform:uppercase;">{label}</div>'
        f'<div style="font-size:1.3rem; font-weight:800; color:#0f172a; margin-top:0.15rem; '
        f'font-variant-numeric:tabular-nums;">{value}</div>'
        f"</div>"
        for label, value in info["metrics"]
    )

    card_html = _flat_html(
        f"""
        <div class="spec-card" style="border-top: 4px solid {info['accent']};">
            <div class="spec-kicker" style="color:{info['accent']};">{info['badge']}</div>
            <div class="spec-value" style="margin-bottom:0.45rem;">{algorithm_name}</div>
            <p style="font-size:0.98rem; color:#334155; line-height:1.58; margin-bottom:0.85rem;">
                {info['description']}
            </p>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.85rem; margin-bottom:0.95rem;">
                <div style="padding:0.75rem 0.9rem; border-radius:0.8rem; background:#f0fdfa; border:1px solid #ccf0ea;">
                    <div style="font-size:0.84rem; font-weight:700; color:#0f766e; margin-bottom:0.35rem;">Kelebihan</div>
                    <ul style="margin:0; padding-left:1.15rem; font-size:0.9rem; color:#1e293b; line-height:1.5;">{strengths_html}</ul>
                </div>
                <div style="padding:0.75rem 0.9rem; border-radius:0.8rem; background:#fffbeb; border:1px solid #fde68a;">
                    <div style="font-size:0.84rem; font-weight:700; color:#b45309; margin-bottom:0.35rem;">Kekurangan</div>
                    <ul style="margin:0; padding-left:1.15rem; font-size:0.9rem; color:#1e293b; line-height:1.5;">{weaknesses_html}</ul>
                </div>
            </div>
            <div style="font-size:0.82rem; font-weight:700; color:#475569; margin-bottom:0.45rem;">
                Hasil Evaluasi Eksperimen Penelitian (Data Testing Sebelumnya)
            </div>
            <div style="display:flex; flex-wrap:wrap; gap:0.55rem;">{metrics_html}</div>
        </div>
        """
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_profile_interpretation_card(
    class_id: int, class_labels: dict[int, str], header_prefix: str = ""
):
    """Render one GMM burnout profile interpretation card."""
    detail = PROFILE_DETAILS.get(
        class_id,
        {
            "code": f"Profile {class_id}",
            "fallback_name": class_labels.get(class_id, f"Profile {class_id}"),
            "color": "#475569",
            "soft_bg": "#f8fafc",
            "border": "#cbd5e1",
            "exhaustion": "-",
            "cynicism": "-",
            "inefficacy": "-",
            "respondents": "-",
            "interpretation": "Profil berdasarkan pemetaan kelas model.",
        },
    )
    meta_label = class_labels.get(class_id)
    title = profile_short_name(class_id, class_labels)
    kicker = f"{header_prefix}{detail['code']}" if header_prefix else detail["code"]
    meta_line = (
        f'<div style="font-size:0.88rem; color:#475569; margin-top:0.15rem;">'
        f"Label metadata: <strong>{meta_label}</strong></div>"
        if meta_label
        else ""
    )

    card_html = _flat_html(
        f"""
        <div class="result-kpi" style="border-top:4px solid {detail['color']}; background:{detail['soft_bg']}; border-color:{detail['border']};">
            <div class="result-kpi-label" style="color:{detail['color']};">{kicker}</div>
            <div style="font-size:1.3rem; font-weight:800; color:#0f172a; line-height:1.25;">{title}</div>
            {meta_line}
            <p style="font-size:0.95rem; color:#334155; line-height:1.58; margin:0.65rem 0 0.85rem;">
                {detail['interpretation']}
            </p>
            <div style="font-size:0.82rem; font-weight:700; color:#475569; margin-bottom:0.35rem;">
                Rata-rata Dimensi Profil pada Eksperimen GMM ({detail['respondents']} responden):
            </div>
            <div style="display:flex; flex-wrap:wrap; gap:0.5rem;">
                <span style="padding:0.28rem 0.68rem; border-radius:999px; background:#ffffff; border:1px solid #e2e8f0; font-size:0.86rem; font-weight:600; color:#0f172a;">Exhaustion: {detail['exhaustion']}</span>
                <span style="padding:0.28rem 0.68rem; border-radius:999px; background:#ffffff; border:1px solid #e2e8f0; font-size:0.86rem; font-weight:600; color:#0f172a;">Cynicism: {detail['cynicism']}</span>
                <span style="padding:0.28rem 0.68rem; border-radius:999px; background:#ffffff; border:1px solid #e2e8f0; font-size:0.86rem; font-weight:600; color:#0f172a;">Inefficacy: {detail['inefficacy']}</span>
            </div>
        </div>
        """
    )
    st.markdown(card_html, unsafe_allow_html=True)


def _render_single_result(model_result: dict, class_labels: dict[int, str]):
    pred_cls = model_result["predicted_class"]
    probs = model_result["probabilities"]
    pred_prob_pct = probs.get(pred_cls, 0.0) * 100.0
    detail = PROFILE_DETAILS.get(pred_cls, {"color": "#0f766e", "code": f"Profile {pred_cls}"})

    left_col, right_col = st.columns([1.15, 1.0], gap="large")
    with left_col:
        st.markdown(
            _flat_html(
                f"""
                <div class="result-kpi" style="border-top: 4px solid {detail['color']};">
                    <div class="result-kpi-label" style="color:{detail['color']};">Estimasi Profil · {model_result['model_name']}</div>
                    <div class="result-kpi-sub">Kode kelas model: <strong>Profile {pred_cls} (Kelas {pred_cls})</strong></div>
                    <div style="font-size:1.65rem; font-weight:800; color:#0f172a; line-height:1.25; margin-bottom:0.45rem;">{profile_display_name(pred_cls, class_labels)}</div>
                    <div style="display:inline-flex; align-items:center; gap:0.5rem; padding:0.4rem 0.9rem; border-radius:999px; background:#f0fdfa; border:1px solid #99f6e4; color:#0f766e; font-size:0.98rem; font-weight:700; margin-bottom:0.65rem;">Probabilitas kelas terpilih: {pred_prob_pct:.2f}%</div>
                    <div class="result-kpi-desc">Hasil ini menunjukkan kecenderungan profil berdasarkan estimasi model <strong>{model_result['model_name']}</strong> dari 28 variabel prediktor yang Anda masukkan.</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    with right_col:
        render_profile_interpretation_card(pred_cls, class_labels)

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    prob_cols = st.columns(len(probs), gap="medium")
    for col_box, (class_id, prob_val) in zip(prob_cols, probs.items()):
        p_detail = PROFILE_DETAILS.get(class_id, {"color": "#475569"})
        is_top = class_id == pred_cls
        border_style = (
            f"border: 2px solid {p_detail['color']};"
            if is_top
            else "border: 1px solid #e2e8f0;"
        )
        with col_box:
            st.markdown(
                _flat_html(
                    f"""
                    <div class="spec-card" style="{border_style}">
                        <div class="spec-kicker" style="color:{p_detail['color']};">Profile {class_id}{' · Terpilih' if is_top else ''}</div>
                        <div class="spec-value" style="font-variant-numeric:tabular-nums;">{prob_val * 100:.2f}%</div>
                        <div class="spec-note">{profile_short_name(class_id, class_labels)}</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(f"#### Distribusi Probabilitas Profil — {model_result['model_name']}")
        class_ids = list(probs.keys())
        y_labels = [
            f"Profile {cid} · {profile_short_name(cid, class_labels)}" for cid in class_ids
        ]
        x_vals = [probs[cid] * 100.0 for cid in class_ids]
        bar_colors = [PROFILE_DETAILS.get(cid, {"color": "#0f766e"})["color"] for cid in class_ids]

        fig = go.Figure(
            go.Bar(
                x=x_vals,
                y=y_labels,
                orientation="h",
                marker=dict(color=bar_colors, cornerradius=8),
                text=[f"  {val:.2f}%" for val in x_vals],
                textposition="outside",
                textfont=dict(size=14, color="#0f172a"),
                cliponaxis=False,
                width=0.52,
                hovertemplate="<b>%{y}</b><br>Probabilitas: %{x:.2f}%<extra></extra>",
            )
        )
        fig.update_layout(
            height=275,
            margin=dict(l=10, r=70, t=12, b=42),
            xaxis_title="Probabilitas Estimasi (%)",
            yaxis_title=None,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans, sans-serif", color="#0f172a", size=14),
        )
        fig.update_xaxes(
            range=[0, 108],
            zeroline=True,
            zerolinecolor="#cbd5e1",
            gridcolor="#eef2f6",
            ticksuffix="%",
            tickfont=dict(color="#64748b", size=13),
        )
        fig.update_yaxes(autorange="reversed", tickfont=dict(size=14, color="#0f172a"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _render_comparison_result(output: dict):
    rf_res = output["results"]["Random Forest"]
    lr_res = output["results"]["Logistic Regression"]
    class_labels = output["class_labels"]
    same_prediction = output["agreement"]

    rf_cls = rf_res["predicted_class"]
    lr_cls = lr_res["predicted_class"]

    if same_prediction:
        st.markdown(
            _flat_html(
                f"""
                <div style="padding:1.1rem 1.35rem; border-radius:1rem; background:#f0fdfa; border:1px solid #99f6e4; margin-bottom:1rem;">
                    <div style="font-size:1.08rem; font-weight:800; color:#0f766e; margin-bottom:0.25rem;">✓ Kedua Model Menghasilkan Profil yang Sama: Profile {rf_cls} ({profile_short_name(rf_cls, class_labels)})</div>
                    <div style="font-size:0.95rem; color:#134e4a; line-height:1.55;">Random Forest dan Logistic Regression sama-sama memperkirakan kecenderungan pada <strong>Profile {rf_cls}</strong>. Meskipun kedua model sepakat, kesamaan hasil bukan jaminan bahwa prediksi pasti benar — nilai ini tetap merupakan estimasi statistik dari data input.</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            _flat_html(
                f"""
                <div style="padding:1.1rem 1.35rem; border-radius:1rem; background:#fffbeb; border:1px solid #fde68a; margin-bottom:1rem;">
                    <div style="font-size:1.08rem; font-weight:800; color:#b45309; margin-bottom:0.25rem;">⚖ Hasil Prediksi Kedua Model Berbeda</div>
                    <div style="font-size:0.95rem; color:#78350f; line-height:1.55;"><strong>Random Forest</strong> memperkirakan kecenderungan ke <strong>Profile {rf_cls} ({profile_short_name(rf_cls, class_labels)})</strong>, sedangkan <strong>Logistic Regression</strong> memperkirakan kecenderungan ke <strong>Profile {lr_cls} ({profile_short_name(lr_cls, class_labels)})</strong>. Perbedaan ini wajar terjadi karena Random Forest menangkap interaksi nonlinear melalui kumpulan decision tree, sementara Logistic Regression menilai kontribusi linear variabel pada ruang log-odds. Kedua hasil ditampilkan berdampingan tanpa digabungkan atau dirata-ratakan.</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    c_rf, c_lr = st.columns(2, gap="large")
    for col_box, res, accent in (
        (c_rf, rf_res, "#0f766e"),
        (c_lr, lr_res, "#2563eb"),
    ):
        cls_id = res["predicted_class"]
        top_pct = res["probabilities"].get(cls_id, 0.0) * 100.0
        with col_box:
            st.markdown(
                _flat_html(
                    f"""
                    <div class="result-kpi" style="border-top:4px solid {accent};">
                        <div class="result-kpi-label" style="color:{accent};">{res['model_name']}</div>
                        <div class="result-kpi-sub">Kode kelas: <strong>Profile {cls_id} (Kelas {cls_id})</strong></div>
                        <div style="font-size:1.35rem; font-weight:800; color:#0f172a; line-height:1.25; margin-bottom:0.4rem;">{profile_display_name(cls_id, class_labels)}</div>
                        <div style="font-size:1rem; font-weight:700; color:{accent};">Probabilitas kelas terpilih: {top_pct:.2f}%</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    all_classes = sorted(set(rf_res["probabilities"]) | set(lr_res["probabilities"]))
    table_rows = [
        {
            "Informasi": "Prediksi profil",
            "Random Forest": f"Profile {rf_cls} — {profile_short_name(rf_cls, class_labels)}",
            "Logistic Regression": f"Profile {lr_cls} — {profile_short_name(lr_cls, class_labels)}",
        }
    ]
    for cid in all_classes:
        table_rows.append(
            {
                "Informasi": f"Profile {cid} ({profile_short_name(cid, class_labels)})",
                "Random Forest": f"{rf_res['probabilities'].get(cid, 0.0) * 100:.2f}%",
                "Logistic Regression": f"{lr_res['probabilities'].get(cid, 0.0) * 100:.2f}%",
            }
        )

    with st.container(border=True):
        st.markdown("#### Tabel Perbandingan Hasil Kedua Model")
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### Grafik Perbandingan Probabilitas Profil")
        x_labels = [f"Profile {cid}<br>({profile_short_name(cid, class_labels)})" for cid in all_classes]
        rf_vals = [rf_res["probabilities"].get(cid, 0.0) * 100.0 for cid in all_classes]
        lr_vals = [lr_res["probabilities"].get(cid, 0.0) * 100.0 for cid in all_classes]

        fig = go.Figure(
            data=[
                go.Bar(
                    name="Random Forest",
                    x=x_labels,
                    y=rf_vals,
                    marker=dict(color="#0f766e", cornerradius=6),
                    text=[f"{v:.1f}%" for v in rf_vals],
                    textposition="outside",
                    textfont=dict(size=13, color="#0f172a"),
                    hovertemplate="<b>Random Forest</b><br>%{x}<br>Probabilitas: %{y:.2f}%<extra></extra>",
                ),
                go.Bar(
                    name="Logistic Regression",
                    x=x_labels,
                    y=lr_vals,
                    marker=dict(color="#2563eb", cornerradius=6),
                    text=[f"{v:.1f}%" for v in lr_vals],
                    textposition="outside",
                    textfont=dict(size=13, color="#0f172a"),
                    hovertemplate="<b>Logistic Regression</b><br>%{x}<br>Probabilitas: %{y:.2f}%<extra></extra>",
                ),
            ]
        )
        fig.update_layout(
            barmode="group",
            height=340,
            margin=dict(l=10, r=15, t=28, b=48),
            yaxis_title="Probabilitas Estimasi (%)",
            xaxis_title=None,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans, sans-serif", color="#0f172a", size=14),
        )
        fig.update_yaxes(
            range=[0, 112],
            gridcolor="#eef2f6",
            ticksuffix="%",
            tickfont=dict(color="#64748b", size=13),
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    st.markdown("#### Penjelasan Profil Hasil Estimasi")
    if same_prediction:
        render_profile_interpretation_card(rf_cls, class_labels)
    else:
        exp_left, exp_right = st.columns(2, gap="large")
        with exp_left:
            render_profile_interpretation_card(
                rf_cls, class_labels, header_prefix="Prediksi Random Forest · "
            )
        with exp_right:
            render_profile_interpretation_card(
                lr_cls, class_labels, header_prefix="Prediksi Logistic Regression · "
            )


def render_classification_results(output: dict | None, active_mode: str):
    """Render classification results section inside the unified Prediksi Individu page."""
    st.markdown("### Hasil Klasifikasi Profil Burnout")

    if output is None:
        st.markdown(
            _flat_html(
                f"""
                <div class="empty-result-card">
                    <div class="empty-result-icon">🎯</div>
                    <div>
                        <div style="font-size:1.12rem; font-weight:700; color:#0f172a; margin-bottom:0.25rem;">Belum ada hasil klasifikasi pada sesi ini</div>
                        <div style="font-size:1rem; line-height:1.55;">Model klasifikasi aktif saat ini: <strong>{active_mode}</strong>. Lengkapi 28 variabel di atas lalu tekan tombol prediksi untuk melihat estimasi profil burnout beserta probabilitas tiap kelas.</div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        return

    if output["mode"] != active_mode:
        st.info(
            f"Hasil di bawah ini dihitung dengan mode **{output['mode']}**. "
            f"Mode aktif yang Anda pilih sekarang adalah **{active_mode}** — klik tombol prediksi lagi untuk memperbarui."
        )

    if output["mode"] == "Bandingkan Kedua Model":
        _render_comparison_result(output)
    else:
        only_model = output["mode"]
        _render_single_result(output["results"][only_model], output["class_labels"])

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    with st.expander("Lihat ringkasan seluruh 3 profil burnout hasil pemodelan GMM", expanded=False):
        cols = st.columns(3, gap="medium")
        for col_box, cid in zip(cols, (0, 1, 2)):
            with col_box:
                render_profile_interpretation_card(cid, output["class_labels"])

    st.caption(
        "Keterbatasan Model: Hasil klasifikasi merupakan estimasi kecenderungan profil "
        "berdasarkan model Machine Learning dari data yang dimasukkan, bukan diagnosis medis "
        "dan tidak menyatakan mahasiswa pasti mengalami burnout."
    )
