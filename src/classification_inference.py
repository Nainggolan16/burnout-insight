"""Model loading, feature alignment, and inference for burnout profile classification."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

from src.classification_transformers import IQRWinsorizer
from src.feature_schema import FEATURE_COLUMNS
from src.schema_validation import FeatureValidationError, validate_feature_frame


CLASSIFICATION_MODEL_DIR = (
    Path(__file__).resolve().parents[1] / "models" / "burnout_classification_models"
)
METADATA_FILENAME = "classification_metadata.json"

DEFAULT_MODEL_FILES = {
    "Random Forest": "random_forest_burnout.joblib",
    "Logistic Regression": "logistic_regression_burnout.joblib",
}

BINARY_FEATURE_COLUMNS = (
    "Status_Bekerja",
    "Status_Merokok",
    "Konsumsi_Alkohol",
    "Status_Hubungan_Romantis",
)

BINARY_MAPPING = {"Tidak": 0, "Ya": 1}

FORBIDDEN_BURNOUT_PREFIXES = ("Exh", "Cyn", "Inf")
FORBIDDEN_DIMENSION_NAMES = {"Exhaustion", "Cynicism", "Inefficacy"}


class ClassificationModelError(RuntimeError):
    """Raised when classification artifacts, metadata, or pipelines are invalid."""


def _register_winsorizer_in_main():
    """Ensure ``__main__.IQRWinsorizer`` resolves when unpickling Colab joblib files."""
    main_module = sys.modules.get("__main__")
    if main_module is None:
        return None, False
    had_attr = hasattr(main_module, "IQRWinsorizer")
    previous = getattr(main_module, "IQRWinsorizer", None)
    setattr(main_module, "IQRWinsorizer", IQRWinsorizer)
    return (main_module, previous, had_attr), True


def _restore_winsorizer_in_main(saved_state):
    if saved_state is None:
        return
    main_module, previous, had_attr = saved_state
    if had_attr:
        setattr(main_module, "IQRWinsorizer", previous)
    elif hasattr(main_module, "IQRWinsorizer"):
        delattr(main_module, "IQRWinsorizer")


@st.cache_resource(show_spinner=False)
def load_classification_bundle():
    """Load metadata and both fitted classification pipelines once per server process."""
    model_dir = CLASSIFICATION_MODEL_DIR
    if not model_dir.is_dir():
        raise ClassificationModelError(
            f"Folder model klasifikasi tidak ditemukan: `{model_dir}`. "
            "Pastikan artefak model tersedia sebelum menjalankan klasifikasi."
        )

    metadata_path = model_dir / METADATA_FILENAME
    if not metadata_path.is_file():
        raise ClassificationModelError(
            f"File metadata klasifikasi tidak ditemukan: `{metadata_path}`."
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ClassificationModelError(
            f"File metadata klasifikasi tidak dapat dibaca: {error}"
        ) from error

    metadata_columns = metadata.get("feature_columns")
    if not isinstance(metadata_columns, list) or len(metadata_columns) != 28:
        raise ClassificationModelError(
            "Daftar `feature_columns` pada `classification_metadata.json` tidak lengkap "
            "(wajib memuat tepat 28 variabel prediktor)."
        )
    metadata_columns = tuple(str(col) for col in metadata_columns)

    for col in metadata_columns:
        if col.startswith(FORBIDDEN_BURNOUT_PREFIXES) or col in FORBIDDEN_DIMENSION_NAMES:
            raise ClassificationModelError(
                f"Fitur terlarang terdeteksi pada metadata klasifikasi: {col}"
            )

    if set(metadata_columns) != set(FEATURE_COLUMNS):
        raise ClassificationModelError(
            "Daftar 28 fitur pada `classification_metadata.json` tidak cocok dengan "
            "skema 28 variabel prediktor aplikasi."
        )

    models_spec = metadata.get("models", {})
    model_files = {
        name: models_spec.get(name, {}).get("file", default_file)
        for name, default_file in DEFAULT_MODEL_FILES.items()
    }

    missing_files = [
        str(model_dir / filename)
        for filename in model_files.values()
        if not (model_dir / filename).is_file()
    ]
    if missing_files:
        raise ClassificationModelError(
            "File model klasifikasi tidak ditemukan: "
            + ", ".join(missing_files)
            + ". Aplikasi tidak membuat model pengganti secara otomatis."
        )

    loaded_models = {}
    version_warnings = []

    saved_state, _ = _register_winsorizer_in_main()
    try:
        for model_name, filename in model_files.items():
            file_path = model_dir / filename
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always", InconsistentVersionWarning)
                try:
                    pipeline = joblib.load(file_path)
                except Exception as error:
                    raise ClassificationModelError(
                        f"Gagal memuat model {model_name} (`{filename}`): {error}"
                    ) from error

            for w in caught_warnings:
                if issubclass(w.category, InconsistentVersionWarning):
                    msg = str(w.message)
                    if msg not in version_warnings:
                        version_warnings.append(msg)

            _verify_pipeline_contract(model_name, pipeline, metadata_columns)
            loaded_models[model_name] = pipeline
    finally:
        _restore_winsorizer_in_main(saved_state)

    class_labels = _extract_class_labels(metadata)

    return {
        "metadata": metadata,
        "feature_columns": metadata_columns,
        "class_labels": class_labels,
        "models": loaded_models,
        "model_files": {
            name: str(model_dir / filename) for name, filename in model_files.items()
        },
        "version_warnings": tuple(version_warnings),
    }


def _verify_pipeline_contract(model_name, pipeline, expected_columns):
    """Verify steps, IQRWinsorizer state, exact 28 feature names/order, and classes_."""
    if not hasattr(pipeline, "named_steps"):
        raise ClassificationModelError(
            f"Model {model_name} tidak berupa scikit-learn Pipeline yang valid."
        )

    winsor = pipeline.named_steps.get("winsor")
    if winsor is not None:
        if not isinstance(winsor, IQRWinsorizer) or not getattr(winsor, "bounds_", None):
            raise ClassificationModelError(
                f"Transformer `IQRWinsorizer` pada model {model_name} tidak memiliki "
                "batas winsorization (`bounds_`) yang valid."
            )

    scaler = pipeline.named_steps.get("scaler")
    pipeline_columns = getattr(pipeline, "feature_names_in_", None)
    if pipeline_columns is None and scaler is not None:
        pipeline_columns = getattr(scaler, "feature_names_in_", None)
    if pipeline_columns is None:
        raise ClassificationModelError(
            f"Urutan fitur (`feature_names_in_`) pada pipeline {model_name} tidak ditemukan."
        )

    pipeline_columns = tuple(str(col) for col in pipeline_columns)
    if pipeline_columns != expected_columns:
        raise ClassificationModelError(
            f"Urutan atau nama fitur pada pipeline {model_name} tidak cocok dengan "
            "`classification_metadata.json`."
        )

    if not hasattr(pipeline, "predict") or not hasattr(pipeline, "predict_proba"):
        raise ClassificationModelError(
            f"Model {model_name} tidak mendukung `predict` dan `predict_proba`."
        )

    classes = getattr(pipeline, "classes_", None)
    if classes is None or len(classes) == 0:
        raise ClassificationModelError(
            f"Atribut `classes_` tidak tersedia pada model {model_name}."
        )


def _extract_class_labels(metadata):
    """Read class_labels from metadata as {int_class: label_str}."""
    raw = metadata.get("class_labels", {})
    labels = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            try:
                labels[int(key)] = str(value)
            except (TypeError, ValueError):
                continue
    return labels


def prepare_classification_features(frame, expected_columns=None):
    """Validate and encode the 28 predictors to match the classification training input.

    Only applies the pre-pipeline categorical encodings learned from the training
    notebook:
    - ``Semester``: ``"Semester N"`` -> integer ``N``
    - 4 binary ``Ya``/``Tidak`` columns -> ``1``/``0``

    IQR winsorization and StandardScaler are NOT applied here because both steps
    already live inside each saved scikit-learn Pipeline.
    """
    validated = validate_feature_frame(frame)
    target_columns = tuple(expected_columns) if expected_columns is not None else FEATURE_COLUMNS

    missing = [col for col in target_columns if col not in validated.columns]
    extra = [col for col in validated.columns if col not in target_columns]
    if missing or extra:
        raise FeatureValidationError(
            "Kolom input klasifikasi tidak sesuai dengan 28 variabel model."
        )

    prepared = validated.loc[:, target_columns].copy()

    # Semester: "Semester N" -> int N
    semester_clean = prepared["Semester"].astype(str).str.replace(
        "Semester ", "", regex=False
    )
    prepared["Semester"] = pd.to_numeric(semester_clean, errors="raise").astype("int64")

    # Binary categorical columns: "Tidak" -> 0, "Ya" -> 1
    for col in BINARY_FEATURE_COLUMNS:
        mapped = prepared[col].map(BINARY_MAPPING)
        if mapped.isna().any():
            invalid_vals = prepared.loc[mapped.isna(), col].unique().tolist()
            raise FeatureValidationError(
                f"Kolom {col} memuat nilai kategori tidak dikenal: {invalid_vals}"
            )
        prepared[col] = mapped.astype("int64")

    # Verify all 28 features are finite numeric values before passing into pipeline
    for col in target_columns:
        numeric_col = pd.to_numeric(prepared[col], errors="coerce")
        if numeric_col.isna().any() or not np.isfinite(numeric_col.to_numpy(dtype=float)).all():
            raise FeatureValidationError(
                f"Kolom {col} memuat nilai kosong atau non-numerik setelah encoding."
            )

    if tuple(prepared.columns) != target_columns:
        raise FeatureValidationError(
            "Urutan kolom hasil persiapan fitur tidak cocok dengan model klasifikasi."
        )

    return prepared


def _predict_single_model(model_name, pipeline, features, class_labels):
    """Run predict + predict_proba for one pipeline and map probabilities via classes_."""
    classes_raw = np.asarray(pipeline.classes_)
    classes = [int(c) for c in classes_raw]

    predicted_raw = np.asarray(pipeline.predict(features.copy())).reshape(-1)
    proba_raw = np.asarray(pipeline.predict_proba(features.copy()), dtype=float)

    if len(predicted_raw) != len(features) or proba_raw.shape != (len(features), len(classes)):
        raise ClassificationModelError(
            f"Bentuk output model {model_name} tidak sesuai dengan jumlah kelas."
        )

    if not np.isfinite(proba_raw).all():
        raise ClassificationModelError(
            f"Model {model_name} menghasilkan nilai probabilitas non-finite."
        )

    row_proba = proba_raw[0]
    proba_sum = float(row_proba.sum())
    if not np.isclose(proba_sum, 1.0, atol=1e-3):
        raise ClassificationModelError(
            f"Jumlah probabilitas model {model_name} tidak valid ({proba_sum:.4f})."
        )

    # Strictly map probabilities using pipeline.classes_, never assuming [0, 1, 2]
    probabilities_by_class = {
        class_id: float(row_proba[idx]) for idx, class_id in enumerate(classes)
    }
    ordered_probabilities = {
        class_id: probabilities_by_class[class_id] for class_id in sorted(probabilities_by_class)
    }

    predicted_class = int(predicted_raw[0])
    return {
        "model_name": model_name,
        "predicted_class": predicted_class,
        "predicted_label": class_labels.get(predicted_class, f"Profile {predicted_class}"),
        "classes_order": classes,
        "probabilities": ordered_probabilities,
    }


def predict_burnout_profile(frame, mode="Random Forest"):
    """Predict burnout profile using Random Forest, Logistic Regression, or both."""
    valid_modes = {"Random Forest", "Logistic Regression", "Bandingkan Kedua Model"}
    if mode not in valid_modes:
        raise ValueError(f"Mode algoritma tidak dikenali: {mode}")

    bundle = load_classification_bundle()
    expected_columns = bundle["feature_columns"]
    class_labels = bundle["class_labels"]
    models = bundle["models"]

    features = prepare_classification_features(frame, expected_columns=expected_columns)

    selected_models = (
        ("Random Forest", "Logistic Regression")
        if mode == "Bandingkan Kedua Model"
        else (mode,)
    )

    results = {}
    for model_name in selected_models:
        results[model_name] = _predict_single_model(
            model_name, models[model_name], features, class_labels
        )

    agreement = None
    if mode == "Bandingkan Kedua Model":
        rf_cls = results["Random Forest"]["predicted_class"]
        lr_cls = results["Logistic Regression"]["predicted_class"]
        agreement = rf_cls == lr_cls

    return {
        "mode": mode,
        "results": results,
        "agreement": agreement,
        "class_labels": class_labels,
        "version_warnings": bundle["version_warnings"],
    }
