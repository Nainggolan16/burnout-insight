"""Input-column and training-schema validation shared by both prediction flows."""

import pandas as pd

from src.feature_schema import (
    FEATURE_COLUMNS,
    FEATURE_SCHEMA,
    allowed_categories,
    effective_max_value,
    is_feature_schema_verified,
)


class FeatureValidationError(ValueError):
    """Raised when submitted features do not match the verified model schema."""


def order_feature_columns(frame):
    """Require exactly the 28 input columns and return them in model order."""
    if not isinstance(frame, pd.DataFrame):
        raise FeatureValidationError("Input harus berupa tabel pandas.")
    if frame.columns.duplicated().any():
        duplicate_names = frame.columns[frame.columns.duplicated()].tolist()
        raise FeatureValidationError(
            "Nama kolom duplikat: " + ", ".join(map(str, duplicate_names))
        )

    missing = [name for name in FEATURE_COLUMNS if name not in frame.columns]
    extra = [name for name in frame.columns if name not in FEATURE_COLUMNS]
    problems = []
    if missing:
        problems.append("Kolom wajib yang belum ada: " + ", ".join(missing))
    if extra:
        problems.append("Kolom di luar 28 fitur: " + ", ".join(map(str, extra)))
    if problems:
        raise FeatureValidationError("\n".join(problems))
    if frame.empty:
        raise FeatureValidationError("Data tidak berisi baris untuk diprediksi.")

    return frame.loc[:, FEATURE_COLUMNS].copy()


def validate_feature_frame(frame):
    """Validate and cast a feature table using only verified schema metadata."""
    ordered = order_feature_columns(frame)
    if not is_feature_schema_verified():
        raise FeatureValidationError(
            "Tipe data, kategori, rentang, dan encoding fitur belum diverifikasi "
            "dari data training. Prediksi belum dapat dijalankan."
        )

    for column_name in FEATURE_COLUMNS:
        spec = FEATURE_SCHEMA[column_name]
        values = ordered[column_name]
        missing_mask = values.isna()
        if not spec["nullable"] and missing_mask.any():
            rows = (missing_mask[missing_mask].index + 1).tolist()
            raise FeatureValidationError(
                f"Kolom {column_name} wajib diisi (baris: {rows[:10]})."
            )

        kind = spec["kind"]
        if kind in {"integer", "number"}:
            numeric = pd.to_numeric(values, errors="coerce")
            invalid_mask = values.notna() & numeric.isna()
            if invalid_mask.any():
                rows = (invalid_mask[invalid_mask].index + 1).tolist()
                raise FeatureValidationError(
                    f"Kolom {column_name} memuat nilai non-numerik "
                    f"(baris: {rows[:10]})."
                )

            if kind == "integer":
                fractional_mask = numeric.notna() & (numeric % 1 != 0)
                if fractional_mask.any():
                    rows = (fractional_mask[fractional_mask].index + 1).tolist()
                    raise FeatureValidationError(
                        f"Kolom {column_name} harus berisi bilangan bulat "
                        f"(baris: {rows[:10]})."
                    )

            _validate_bounds(column_name, numeric, spec)
            ordered[column_name] = numeric.astype(spec["dtype"])
        elif kind == "category":
            allowed = allowed_categories(column_name, spec)
            invalid_mask = values.notna() & ~values.isin(allowed)
            if invalid_mask.any():
                invalid_values = values[invalid_mask].drop_duplicates().tolist()
                raise FeatureValidationError(
                    f"Nilai kolom {column_name} tidak ada dalam kategori training: "
                    f"{invalid_values[:10]}"
                )
            if spec["dtype"] == "category":
                ordered[column_name] = pd.Categorical(
                    values,
                    categories=allowed,
                    ordered=spec.get("ordered", False),
                )
            else:
                ordered[column_name] = values.astype(spec["dtype"])
        elif kind == "text":
            non_text_mask = values.notna() & ~values.map(lambda value: isinstance(value, str))
            if non_text_mask.any():
                raise FeatureValidationError(f"Kolom {column_name} harus berupa teks.")
            ordered[column_name] = values.astype(spec["dtype"])

    return ordered


def _validate_bounds(column_name, values, spec):
    minimum = spec["min_value"]
    maximum = effective_max_value(column_name, spec)
    below = values.notna() & (values < minimum)
    above = values.notna() & (values > maximum)
    if below.any() or above.any():
        raise FeatureValidationError(
            f"Kolom {column_name} harus berada pada rentang "
            f"{minimum} sampai {maximum}."
        )
