"""Interactive, self-explanatory individual prediction questionnaire."""

import pandas as pd
import streamlit as st

from src.feature_schema import (
    FEATURE_COLUMNS,
    FEATURE_GROUPS,
    FEATURE_SCHEMA,
    allowed_categories,
    effective_max_value,
    is_feature_schema_verified,
)
from src.form_metadata import FEATURE_UI, GROUP_META
from src.schema_validation import FeatureValidationError, validate_feature_frame


def _widget_key(column_name):
    return f"individual_{column_name}"


def _initial_value(column_name):
    ui = FEATURE_UI.get(column_name, {})
    if ui.get("control") == "slider":
        return ui["default"]
    return None


def _ensure_form_state():
    persisted = st.session_state.setdefault("persisted_form_values", {})
    for column_name in FEATURE_COLUMNS:
        if column_name not in persisted:
            persisted[column_name] = _initial_value(column_name)
        key = _widget_key(column_name)
        if key not in st.session_state:
            st.session_state[key] = persisted[column_name]


def _fill_sample_profile():
    persisted = st.session_state.setdefault("persisted_form_values", {})
    for column_name in FEATURE_COLUMNS:
        sample_val = FEATURE_UI[column_name]["sample"]
        persisted[column_name] = sample_val
        st.session_state[_widget_key(column_name)] = sample_val


def _reset_form_state():
    persisted = st.session_state.setdefault("persisted_form_values", {})
    for column_name in FEATURE_COLUMNS:
        init_val = _initial_value(column_name)
        persisted[column_name] = init_val
        st.session_state[_widget_key(column_name)] = init_val
    st.session_state.pop("last_individual_prediction", None)
    st.session_state.pop("last_classification_result", None)


def _is_filled(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _completion_stats():
    group_stats = []
    total_filled = 0
    for group in FEATURE_GROUPS:
        filled = sum(
            1
            for column_name, _ in group["features"]
            if _is_filled(st.session_state.get(_widget_key(column_name)))
        )
        total = len(group["features"])
        total_filled += filled
        group_stats.append((group["name"], filled, total))
    return total_filled, len(FEATURE_COLUMNS), group_stats


def _render_question_header(number, title, question, is_done, status_done_label="Terpilih"):
    status_class = "done" if is_done else "pending"
    status_text = f"✓ {status_done_label}" if is_done else "Belum dipilih"
    st.markdown(
        f"""
        <div class="q-header">
            <div class="q-title-wrap">
                <span class="q-index">{number:02d}</span>
                <span class="q-title">{title}</span>
            </div>
            <span class="q-status {status_class}">{status_text}</span>
        </div>
        <p class="q-desc">{question}</p>
        """,
        unsafe_allow_html=True,
    )


def _render_field(number, column_name, display_label, values):
    spec = FEATURE_SCHEMA.get(column_name, {})
    ui = FEATURE_UI.get(column_name, {})
    key = _widget_key(column_name)
    title = ui.get("label", display_label)
    question = ui.get("question", f"Masukkan nilai untuk {display_label}.")
    control = ui.get("control")

    if not is_feature_schema_verified():
        with st.container(border=True):
            values[column_name] = st.text_input(
                display_label,
                key=key,
                placeholder="Menunggu verifikasi skema",
                help=f"Nama kolom model: {column_name}. Tipe dan nilainya belum diverifikasi.",
            )
        return

    current_value = st.session_state.get(key)

    with st.container(border=True):
        if control == "likert":
            scale_labels = ui["scale_labels"]
            low_anchor, high_anchor = ui["anchors"]
            selected_badge = (
                scale_labels[current_value] if current_value in scale_labels else None
            )
            _render_question_header(
                number,
                title,
                question,
                is_done=selected_badge is not None,
                status_done_label=selected_badge or "Terpilih",
            )
            values[column_name] = st.segmented_control(
                title,
                options=[1, 2, 3, 4, 5],
                format_func=lambda v, labels=scale_labels: labels[v],
                key=key,
                width="stretch",
                label_visibility="collapsed",
            )
            st.markdown(
                f"""
                <div class="q-anchors">
                    <span>← 1 = {low_anchor}</span>
                    <span>5 = {high_anchor} →</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        elif control == "frequency":
            status_text = f"{current_value} hari/minggu" if current_value is not None else "Terpilih"
            _render_question_header(
                number,
                title,
                question,
                is_done=current_value is not None,
                status_done_label=status_text,
            )
            values[column_name] = st.segmented_control(
                title,
                options=list(range(spec["min_value"], spec["max_value"] + 1)),
                format_func=lambda v: f"{v} hr",
                key=key,
                width="stretch",
                label_visibility="collapsed",
            )
            st.markdown(
                f"""
                <div class="q-anchors">
                    <span>0 hr = Tidak pernah</span>
                    <span>7 hr = Setiap hari</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        elif control == "semester":
            options = allowed_categories(column_name, spec)
            _render_question_header(
                number,
                title,
                question,
                is_done=current_value is not None,
                status_done_label=str(current_value) if current_value else "Terpilih",
            )
            values[column_name] = st.segmented_control(
                title,
                options=options,
                format_func=lambda v: v.replace("Semester ", "Smt "),
                key=key,
                width="stretch",
                label_visibility="collapsed",
            )
            if ui.get("scale_note"):
                st.caption(ui["scale_note"])

        elif control == "binary":
            option_labels = ui.get("option_labels", {})
            options = ["Tidak", "Ya"]
            _render_question_header(
                number,
                title,
                question,
                is_done=current_value is not None,
                status_done_label=option_labels.get(current_value, str(current_value)),
            )
            values[column_name] = st.segmented_control(
                title,
                options=options,
                format_func=lambda v, labels=option_labels: labels.get(v, v),
                key=key,
                width="stretch",
                label_visibility="collapsed",
            )

        elif control == "slider":
            unit = ui.get("unit", "")
            min_val = spec["min_value"]
            max_val = effective_max_value(column_name, spec)
            step = spec.get("step", 1)
            val_display = (
                f"{current_value:.1f} {unit}"
                if isinstance(step, float)
                else f"{int(current_value)} {unit}"
            ).strip()
            _render_question_header(
                number,
                title,
                question,
                is_done=True,
                status_done_label=val_display,
            )
            values[column_name] = st.slider(
                title,
                min_value=min_val,
                max_value=max_val,
                step=step,
                format=ui.get("format"),
                key=key,
                label_visibility="collapsed",
            )
            st.caption(f"Rentang valid: {min_val} – {max_val} {unit}. Geser sesuai kondisi Anda.")

        else:
            _render_question_header(number, title, question, is_done=_is_filled(current_value))
            values[column_name] = st.text_input(
                title,
                key=key,
                label_visibility="collapsed",
            )


def _render_group_contents(group, start_index, values):
    meta = GROUP_META[group["name"]]
    st.markdown(
        f"""
        <div class="section-intro">
            <div>
                <h3 class="section-intro-title">{meta['code']} · Faktor {group['name']}</h3>
                <p class="section-intro-sub">{meta['subtitle']}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Render group items in natural schema order, pairing adjacent compact items
    # (sliders & binary toggles) cleanly into 2 columns while Likert/frequency/semester
    # controls always span full width so every label reads cleanly without truncation.
    features_with_num = [
        (start_index + offset, col, lbl)
        for offset, (col, lbl) in enumerate(group["features"])
    ]
    idx = 0
    while idx < len(features_with_num):
        num, col, lbl = features_with_num[idx]
        ctrl = FEATURE_UI.get(col, {}).get("control")
        is_compact = ctrl in {"slider", "binary"}

        if is_compact and idx + 1 < len(features_with_num):
            next_num, next_col, next_lbl = features_with_num[idx + 1]
            next_ctrl = FEATURE_UI.get(next_col, {}).get("control")
            if next_ctrl in {"slider", "binary"}:
                col_left, col_right = st.columns(2, gap="medium")
                with col_left:
                    _render_field(num, col, lbl, values)
                with col_right:
                    _render_field(next_num, next_col, next_lbl, values)
                idx += 2
                continue

        _render_field(num, col, lbl, values)
        idx += 1


def _missing_fields_by_group(values):
    missing = []
    for group in FEATURE_GROUPS:
        missing_in_group = [
            FEATURE_UI.get(col, {}).get("label", lbl)
            for col, lbl in group["features"]
            if not _is_filled(values.get(col))
        ]
        if missing_in_group:
            missing.append((group["name"], missing_in_group))
    return missing


def render_individual_form(
    submit_label="Jalankan Prediksi Burnout",
    ready_message=None,
    submit_key=None,
):
    """Render the 28 guided fields across 4 tabs and return a validated row on submit."""
    schema_ready = is_feature_schema_verified()
    if not schema_ready:
        st.warning(
            "Dataset atau dokumentasi skema training belum tersedia di folder proyek. "
            "Kolom di bawah ini masih berupa kerangka input; tipe data, kategori, "
            "rentang, dan encoding perlu diverifikasi sebelum prediksi dapat dijalankan."
        )

    _ensure_form_state()

    # Live progress & quick utilities bar
    filled_count, total_count, group_stats = _completion_stats()
    pct = int(round((filled_count / total_count) * 100)) if total_count else 0

    chips_html = "".join(
        f"<span class='group-chip {'complete' if done == tot else ''}'>"
        f"{'✓ ' if done == tot else ''}{name}: {done}/{tot}</span>"
        for name, done, tot in group_stats
    )

    progress_col, action_col = st.columns([3.4, 1.15], gap="medium", vertical_alignment="center")
    with progress_col:
        st.markdown(
            f"""
            <div class="progress-card">
                <div class="progress-header">
                    <span class="progress-title">Progres Pengisian Kuesioner</span>
                    <span class="progress-count">{filled_count} / {total_count} variabel siap ({pct}%)</span>
                </div>
                <div class="progress-track">
                    <div class="progress-fill" style="width: {pct}%;"></div>
                </div>
                <div class="group-chips">{chips_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with action_col:
        st.button(
            "✨ Isi Contoh Mahasiswa",
            on_click=_fill_sample_profile,
            width="stretch",
            help="Mengisi seluruh 28 variabel dengan profil contoh agar Anda dapat langsung mencoba prediksi.",
        )
        st.button(
            "↺ Reset Pilihan",
            on_click=_reset_form_state,
            width="stretch",
            help="Kosongkan kembali seluruh pilihan kuesioner.",
        )

    st.markdown(
        """
        <div class="likert-guide-strip">
            <span style="font-size:1.45rem;">🧭</span>
            <div>
                <strong>Panduan Skala Likert (1–5):</strong> Cukup <strong>klik langsung</strong>
                tombol pilihan yang paling menggambarkan kondisi Anda — arti setiap angka
                tertera jelas pada tombol. Pindah antar tab di bawah untuk melengkapi keempat kelompok faktor.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    values = {}
    tab_labels = [GROUP_META[group["name"]]["tab_label"] for group in FEATURE_GROUPS]
    tabs = st.tabs(tab_labels)

    running_index = 1
    for tab, group in zip(tabs, FEATURE_GROUPS):
        with tab:
            _render_group_contents(group, running_index, values)
        running_index += len(group["features"])

    # Mirror every current widget value into non-widget session_state so switching
    # to Info Model and back never loses the user's 28 answers.
    persisted = st.session_state.setdefault("persisted_form_values", {})
    for column_name, value in values.items():
        persisted[column_name] = value

    # Submit bar
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        missing_groups = _missing_fields_by_group(values)
        remaining = sum(len(items) for _, items in missing_groups)

        info_col, btn_col = st.columns([2.6, 1.1], gap="medium", vertical_alignment="center")
        with info_col:
            if remaining == 0:
                st.markdown(
                    ready_message
                    or "**Semua 28 variabel sudah lengkap.** Klik tombol di samping untuk menghitung estimasi skor burnout."
                )
            else:
                group_names = ", ".join(f"{name} ({len(items)})" for name, items in missing_groups)
                st.markdown(
                    f"**Masih ada {remaining} variabel yang belum dipilih** pada tab: `{group_names}`."
                )
        with btn_col:
            submitted = st.button(
                submit_label,
                key=submit_key,
                type="primary",
                width="stretch",
                disabled=not schema_ready,
                help=(
                    "Tombol akan diaktifkan setelah skema fitur training diverifikasi."
                    if not schema_ready
                    else None
                ),
            )

    if not submitted:
        return None

    if missing_groups:
        details = "\n".join(
            f"- **{group_name}**: {', '.join(items)}" for group_name, items in missing_groups
        )
        st.error(
            "Lengkapi seluruh pilihan terlebih dahulu sebelum menjalankan prediksi:\n\n"
            + details
        )
        return None

    for column_name, value in values.items():
        if isinstance(value, str) and not value.strip():
            values[column_name] = pd.NA

    try:
        return validate_feature_frame(pd.DataFrame([values]))
    except FeatureValidationError as error:
        st.error(str(error))
        return None
