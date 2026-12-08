"""CPU inference with the three fitted TabPFN regressors."""

import gc
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.feature_schema import FEATURE_COLUMNS
from src.preprocessing import preprocess_features


MODEL_FILES = {
    "Exhaustion": "tabpfn_exhaustion.tabpfn_fit",
    "Cynicism": "tabpfn_cynicism.tabpfn_fit",
    "Inefficacy": "tabpfn_inefficacy.tabpfn_fit",
}


def _read_streamlit_secret(key: str) -> str | None:
    """Safely read a non-empty string secret from Streamlit Secrets."""
    secret_not_found = getattr(
        getattr(st, "errors", None), "StreamlitSecretNotFoundError", FileNotFoundError
    )
    try:
        if key in st.secrets:
            value = str(st.secrets[key]).strip()
            if value:
                return value
    except (KeyError, FileNotFoundError, secret_not_found):
        return None
    return None


def _configure_tabpfn_runtime():
    """Configure TabPFN auth tokens and memory-efficient cache settings before loading."""
    # Never trigger interactive browser/stdin auth on headless servers or Windows.
    os.environ.setdefault("TABPFN_NO_BROWSER", "1")
    # Share one built frozen TabPFN v3.5 base network across all 3 regressors (~2.5 GB RAM saved).
    os.environ.setdefault("TABPFN_MODEL_CACHE_SIZE", "1")

    tabpfn_token = _read_streamlit_secret("TABPFN_TOKEN")
    if tabpfn_token:
        os.environ["TABPFN_TOKEN"] = tabpfn_token
    else:
        env_token = os.environ.get("TABPFN_TOKEN", "").strip()
        if env_token:
            os.environ["TABPFN_TOKEN"] = env_token

    # Optional HF_TOKEN from Streamlit Secrets (helps avoid shared-IP rate limits if configured).
    hf_token = _read_streamlit_secret("HF_TOKEN")
    if hf_token and not os.environ.get("HF_TOKEN", "").strip():
        os.environ["HF_TOKEN"] = hf_token


@st.cache_resource(show_spinner=False)
def load_prediction_models():
    """Load every fitted model once per Streamlit server process, on CPU."""
    _configure_tabpfn_runtime()

    try:
        import tabpfn
        from tabpfn.errors import TabPFNHuggingFaceGatedRepoError, TabPFNLicenseError
        from tabpfn.model_loading import (
            _load_checkpoint_cached,
            clear_built_model_cache,
            load_fitted_tabpfn_model,
        )
    except ImportError as error:
        raise RuntimeError(
            "TabPFN belum terpasang. Pasang dependensi proyek dengan "
            "`pip install -r requirements.txt`."
        ) from error

    if tabpfn.__version__ != "10.3.0":
        raise RuntimeError(
            f"Model dilatih dengan TabPFN 10.3.0, sedangkan yang terpasang "
            f"adalah {tabpfn.__version__}. Pasang versi yang tercantum di requirements.txt."
        )

    model_directory = Path(__file__).resolve().parents[1] / "models"
    missing_files = [
        str(model_directory / filename)
        for filename in MODEL_FILES.values()
        if not (model_directory / filename).is_file()
    ]
    if missing_files:
        raise FileNotFoundError("File model tidak ditemukan: " + ", ".join(missing_files))

    models = {}
    try:
        for target, filename in MODEL_FILES.items():
            try:
                model = load_fitted_tabpfn_model(model_directory / filename, device="cpu")
            except TabPFNLicenseError as error:
                raise RuntimeError(
                    "Autentikasi TabPFN belum dikonfigurasi. Pastikan `TABPFN_TOKEN` "
                    "sudah ditambahkan pada Streamlit Community Cloud (Settings → Secrets) "
                    "dan lisensi TabPFN telah disetujui pada akun Prior Labs."
                ) from error
            except TabPFNHuggingFaceGatedRepoError as error:
                raise RuntimeError(
                    "Gagal mengakses repositori bobot TabPFN di Hugging Face. "
                    "Periksa koneksi atau tambahkan `HF_TOKEN` (read-only) pada Streamlit Secrets."
                ) from error

            model_columns = getattr(model, "feature_names_in_", None)
            if model_columns is None:
                raise RuntimeError(f"Metadata nama fitur model {target} tidak tersedia.")
            model_columns = tuple(str(name) for name in model_columns)
            if model_columns != FEATURE_COLUMNS:
                raise RuntimeError(
                    f"Urutan fitur model {target} tidak cocok dengan FEATURE_COLUMNS."
                )
            models[target] = model
    finally:
        # Release the duplicate ~835 MB raw checkpoint dict once all 3 models share the built weights.
        _load_checkpoint_cached.cache_clear()
        clear_built_model_cache()
        gc.collect()

    return models


def predict_outcomes(frame):
    """Return one prediction column per burnout dimension."""
    features = preprocess_features(frame)
    models = load_prediction_models()
    predictions = {}

    for target, model in models.items():
        values = np.asarray(model.predict(features.copy())).reshape(-1)
        if len(values) != len(features):
            raise RuntimeError(
                f"Model {target} mengembalikan jumlah prediksi yang tidak sesuai."
            )
        if not np.issubdtype(values.dtype, np.number):
            raise RuntimeError(f"Model {target} tidak mengembalikan nilai numerik.")
        if not np.isfinite(values).all():
            raise RuntimeError(f"Model {target} mengembalikan nilai prediksi non-finite.")
        predictions[target] = values

    return pd.DataFrame(predictions, index=features.index)
