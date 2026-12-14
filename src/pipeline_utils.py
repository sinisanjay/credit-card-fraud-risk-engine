from dataclasses import dataclass
from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd


@dataclass
class PipelineData:
    estimator: Any
    X_transformed: Union[pd.DataFrame, np.ndarray]
    feature_names: List[str]
    transformed_feature_names: Optional[List[str]] = None


@dataclass
class PipelineUtils:
    """
    Utility class for extracting the final estimator and transformed features
    from a fitted model or pipeline.

    Handles:
    - Plain fitted estimator
    - sklearn Pipeline
    - imblearn Pipeline with samplers such as SMOTE
    - Transformers such as StandardScaler, ColumnTransformer, OneHotEncoder
    """

    @staticmethod
    def get_feature_names(X: Union[pd.DataFrame, np.ndarray]) -> List[str]:
        if isinstance(X, pd.DataFrame):
            return list(X.columns)

        return [f"feature_{i}" for i in range(X.shape[1])]

    @staticmethod
    def _get_transformed_feature_names(
        transformer: Any,
        current_feature_names: List[str]
    ) -> List[str]:
        """
        Try to extract transformed feature names after preprocessing.
        Falls back safely if feature names are unavailable.
        """

        if hasattr(transformer, "get_feature_names_out"):
            try:
                return list(transformer.get_feature_names_out(current_feature_names))
            except Exception:
                try:
                    return list(transformer.get_feature_names_out())
                except Exception:
                    pass

        return current_feature_names

    @staticmethod
    def extract_estimator_and_features(
        saved_model: Any,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> PipelineData:
        """
        Extract final estimator and correctly transformed X.

        Parameters
        ----------
        saved_model:
            A fitted estimator or fitted pipeline.

        X:
            Raw input features. Usually X_test or one transaction.

        Returns
        -------
        PipelineData:
            estimator       -> final model used for SHAP/risk scoring
            X_transformed   -> transformed feature matrix
            feature_names   -> matching feature names
        """

        X_transformed = X.copy() if isinstance(X, pd.DataFrame) else np.array(X).copy()
        feature_names = PipelineUtils.get_feature_names(X)

        # Case 1: plain model, not pipeline
        if not hasattr(saved_model, "steps"):
            return PipelineData(
                estimator=saved_model,
                X_transformed=X_transformed,
                feature_names=feature_names
            )

        steps = saved_model.steps
        final_step_name, final_estimator = steps[-1]

        # Apply all steps before final estimator
        for step_name, step_obj in steps[:-1]:

            # Skip samplers like SMOTE during inference/explainability
            if hasattr(step_obj, "fit_resample"):
                print(f"Skipping sampler step: {step_name}")
                continue

            if hasattr(step_obj, "transform"):
                X_transformed = step_obj.transform(X_transformed)

                '''transformed_feature_names = PipelineUtils._get_transformed_feature_names(
                    step_obj,
                    feature_names
                )'''

                feature_names = [
                    n.split("__")[-1]   # "scaler__Time" -> "Time"
                    for n in PipelineUtils._get_transformed_feature_names(step_obj, feature_names)
                ]

        # Convert back to DataFrame if possible
        if isinstance(X_transformed, np.ndarray):
            if len(feature_names) == X_transformed.shape[1]:
                X_transformed = pd.DataFrame(
                    X_transformed,
                    columns=feature_names,
                    index=X.index if isinstance(X, pd.DataFrame) else None
                )

        return PipelineData(
            estimator=final_estimator,
            X_transformed=X_transformed,
            feature_names=feature_names,
            transformed_feature_names = feature_names
        )
