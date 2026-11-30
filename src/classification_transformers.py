"""Custom scikit-learn transformers required by saved classification pipelines."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class IQRWinsorizer(BaseEstimator, TransformerMixin):
    """Clip selected numeric columns to IQR-derived lower and upper bounds.

    Attribute names (``cols``, ``factor``, ``bounds_``) match the exact state
    serialized inside ``random_forest_burnout.joblib`` and
    ``logistic_regression_burnout.joblib``.
    """

    def __init__(self, cols=None, factor: float = 1.5):
        self.cols = cols
        self.factor = factor

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("IQRWinsorizer membutuhkan input berupa pandas DataFrame.")

        target_cols = (
            list(self.cols)
            if self.cols is not None
            else list(X.select_dtypes(include="number").columns)
        )
        self.bounds_ = {}
        for col in target_cols:
            q1 = X[col].quantile(0.25)
            q3 = X[col].quantile(0.75)
            iqr = q3 - q1
            self.bounds_[col] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("IQRWinsorizer membutuhkan input berupa pandas DataFrame.")

        transformed = X.copy()
        bounds = getattr(self, "bounds_", {})
        for col, (lower, upper) in bounds.items():
            if col in transformed.columns:
                transformed[col] = transformed[col].clip(lower=lower, upper=upper)
        return transformed
