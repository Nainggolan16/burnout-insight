"""Preprocessing copied from the final TabPFN training path in the notebook."""

from src.feature_schema import FEATURE_COLUMNS, FEATURE_SCHEMA, is_feature_schema_verified
from src.schema_validation import validate_feature_frame


def preprocess_features(frame):
    """Select and prepare exactly the DataFrame passed to the fitted regressors.

    The notebook selects ``df[feature_cols].copy()`` and converts only Semester
    from ``"Semester N"`` to integer ``N``. The four object columns stay strings;
    all other numeric values pass through without scaling or encoding.
    """
    if not is_feature_schema_verified():
        raise ValueError("Skema fitur training belum lengkap atau belum tervalidasi.")

    prepared = validate_feature_frame(frame).loc[:, FEATURE_COLUMNS].copy()

    # Match the notebook's exact Semester conversion.
    semester_numbers = prepared["Semester"].str.replace(
        "Semester ", "", regex=False
    )
    prepared["Semester"] = semester_numbers.astype("int64")

    # Match the object dtype used for categorical_features in the training notebook.
    for column_name in FEATURE_COLUMNS:
        if column_name == "Semester":
            expected_dtype = "int64"
        else:
            expected_dtype = FEATURE_SCHEMA[column_name]["model_dtype"]
        prepared[column_name] = prepared[column_name].astype(expected_dtype)

    if tuple(prepared.columns) != FEATURE_COLUMNS:
        raise ValueError("Urutan fitur hasil preprocessing tidak cocok dengan model.")

    actual_dtypes = {name: str(prepared[name].dtype) for name in FEATURE_COLUMNS}
    expected_dtypes = {
        name: FEATURE_SCHEMA[name]["model_dtype"] for name in FEATURE_COLUMNS
    }
    if actual_dtypes != expected_dtypes:
        raise ValueError(
            "Tipe data hasil preprocessing tidak cocok dengan tipe training. "
            f"Ditemukan: {actual_dtypes}"
        )

    return prepared
