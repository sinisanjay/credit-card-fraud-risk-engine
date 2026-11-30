"""Step 3 - Preprocessing.

Builds (but never fits) the feature preprocessor.

Replaces create_preprocessor() from the old src/preprocessing.py and the
scaling done in notebook 03. The preprocessor is fitted later, inside the
end-to-end pipeline in train.py, on X_train only. That keeps test-set
statistics (mean/std of Time and Amount) out of training: no data leakage.
"""

from __future__ import annotations

from typing import List

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from .config import TrainConfig


def build_numeric_pipeline() -> Pipeline:
    """Impute then scale. The imputer is a no-op on the Kaggle data (no NaNs)
    but protects the model when a live transaction arrives with a gap."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def build_preprocessor(cfg: TrainConfig) -> ColumnTransformer:
    """Return an UNFITTED ColumnTransformer.

    - cfg.features.scale (Time, Amount) -> impute + StandardScaler
    - every other column (V1..V28, already PCA-scaled) -> passed through unchanged
    """
    remainder = "passthrough" if cfg.features.passthrough == "remainder" else "drop"
    return ColumnTransformer(
        transformers=[("numeric", build_numeric_pipeline(), list(cfg.features.scale))],
        remainder=remainder,
        verbose_feature_names_out=False,  # keep names as "Time", "V1", ... not "numeric__Time"
    )


def output_feature_names(fitted_preprocessor: ColumnTransformer) -> List[str]:
    """Column names after preprocessing (only works once the pipeline is fitted).
    Useful later for SHAP plots and feature importance."""
    return list(fitted_preprocessor.get_feature_names_out())
