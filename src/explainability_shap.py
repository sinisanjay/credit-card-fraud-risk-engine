from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


try:
    from src.pipeline_utils import PipelineUtils
except ImportError:
    from pipeline_utils import PipelineUtils


@dataclass
class ShapResult:
    """
    Self-contained output of a single SHAP computation.

    Holds everything needed for plotting/explaining. Nothing lives on the
    ShapExplainer instance, so the same ShapExplainer can be reused for many
    independent ShapResults (a 1,000-row batch, a single transaction, another
    batch, ...) without one call clobbering another.
    """
    X_transformed: Union[pd.DataFrame, np.ndarray]
    feature_names: List[str]
    shap_values: Any
    y: Optional[pd.Series] = None

    def positive_class_values(self) -> np.ndarray:
        """SHAP values for the fraud/positive class, normalized to 2D."""
        sv = self.shap_values
        if isinstance(sv, list):
            return sv[1]
        sv = np.array(sv)
        if sv.ndim == 3:
            return sv[:, :, 1]
        return sv


@dataclass
class ShapExplainer:
    model_path: Union[str, Path]
    visuals_dir: Union[str, Path] = "visuals/explainability"

    def __post_init__(self):
        self.model_path = Path(self.model_path)
        self.visuals_dir = Path(self.visuals_dir)
        self.visuals_dir.mkdir(parents=True, exist_ok=True)

        self.model = None       # full saved pipeline -- persistent, set once
        self.estimator = None   # final estimator for SHAP -- persistent, set once
        self.explainer = None   # shap.Explainer -- persistent, built once, reused
                                 # across every compute_shap() call on this model

    def load_model(self) -> "ShapExplainer":
        """Load saved pipeline/model from disk. Returns self."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.model = joblib.load(self.model_path)
        print(f"Loaded model from {self.model_path} (type: {type(self.model).__name__})")
        return self

    def _build_explainer_if_needed(self, X_transformed):
        """
        Build the SHAP explainer once and cache it on self.explainer.
        Reused for every subsequent compute_shap() call -- rebuilding it per
        call would be wasteful, and for TreeExplainer it's a pure function of
        the model anyway (doesn't depend on the data). For KernelExplainer,
        the background sample is taken from whichever data built it first --
        that's expected: the background is meant to be a fixed reference
        distribution, not something that shifts every call.
        """
        if self.explainer is not None:
            return self.explainer

        import shap

        model_type = type(self.estimator).__name__.lower()

        if "tree" in model_type or "forest" in model_type or "boost" in model_type:
            self.explainer = shap.TreeExplainer(self.estimator)
        else:
            background = shap.sample(X_transformed, min(100, len(X_transformed)))
            self.explainer = shap.KernelExplainer(self.estimator.predict, background)

        return self.explainer

    def _expected_value(self) -> float:
        """
        Base (expected) SHAP value for the fraud/positive class -- mirrors how
        ShapResult.positive_class_values() picks class index 1. Handles both the
        scalar form (e.g. KernelExplainer built on .predict) and the per-class
        list/array form (e.g. TreeExplainer on a binary probability model).
        """
        if self.explainer is None:
            raise RuntimeError("No explainer cached yet -- call compute_shap() at least once first.")

        ev = self.explainer.expected_value

        if isinstance(ev, (list, tuple, np.ndarray)):
            ev = np.array(ev).reshape(-1)
            if ev.shape[0] > 1:
                return float(ev[1])  # positive/fraud class
            return float(ev[0])

        return float(ev)

    def compute_shap(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[pd.Series] = None,
    ) -> ShapResult:
        """
        Run X through the pipeline and compute SHAP values for it.
        Pass RAW X here (untransformed) -- the pipeline transform is applied
        internally via PipelineUtils.

        Call this once per batch you want SHAP values for: a 1,000-row batch,
        a single transaction, a different slice -- each call returns its own
        independent ShapResult. Nothing from the call is stored on `self`
        except the (reusable) estimator/explainer, so calling this again
        never clobbers a previous result.
        """
        if self.model is None:
            raise RuntimeError("Call load_model() first.")

        pipeline_data = PipelineUtils.extract_estimator_and_features(
            saved_model=self.model,
            X=X,
        )

        if self.estimator is None:
            self.estimator = pipeline_data.estimator

        X_transformed = pipeline_data.X_transformed
        feature_names = pipeline_data.feature_names
        #feature_names_transformed = pipeline_data.feature_names

        explainer = self._build_explainer_if_needed(X_transformed)
        shap_values = explainer.shap_values(X_transformed)

        print(f"Computed SHAP values: input shape {X_transformed.shape}")

        return ShapResult(
            X_transformed=X_transformed,
            feature_names=feature_names,
            shap_values=shap_values,
            y=y,
        )

    def global_importance(self, result: ShapResult, top_n: int = 15) -> pd.DataFrame:
        """Return global mean absolute SHAP importance for a given result."""
        shap_values_fraud = result.positive_class_values()
        importance = np.abs(shap_values_fraud).mean(axis=0)

        df = pd.DataFrame({
            "feature": result.feature_names,
            "mean_abs_shap": importance,
        })

        return (
            df.sort_values("mean_abs_shap", ascending=False)
              .head(top_n)
              .reset_index(drop=True)
        )

    def explain_instance(self, result: ShapResult, instance_idx: int, top_n: int = 10) -> Dict[str, Any]:
        """Explain one row within `result` (by position) using SHAP + the full pipeline."""
        if self.estimator is None:
            raise RuntimeError("No estimator cached yet -- call compute_shap() at least once first.")

        shap_values_fraud = result.positive_class_values()
        X_t = result.X_transformed

        row_transformed = (
            X_t.iloc[[instance_idx]] if isinstance(X_t, pd.DataFrame)
            else X_t[instance_idx:instance_idx + 1]
        )

        row_raw_index = (
            X_t.index[instance_idx] if isinstance(X_t, pd.DataFrame) else instance_idx
        )

        prediction = int(self.estimator.predict(row_transformed)[0])

        fraud_probability = None
        if hasattr(self.estimator, "predict_proba"):
            fraud_probability = float(self.estimator.predict_proba(row_transformed)[0, 1])

        contribution_values = shap_values_fraud[instance_idx]

        contributions = dict(
            sorted(
                zip(result.feature_names, contribution_values),
                key=lambda x: abs(x[1]),
                reverse=True,
            )
        )

        return {
            "instance_idx": instance_idx,
            "original_index": row_raw_index,
            "prediction": prediction,
            "prediction_label": "Fraud" if prediction == 1 else "Legitimate",
            "fraud_probability": fraud_probability,
            "top_contributions": dict(list(contributions.items())[:top_n]),
            "all_contributions": contributions,
        }

    def plot_global_importance(
        self,
        result: ShapResult,
        top_n: int = 15,
        filename: Optional[str] = "shap_global_importance.png",
    ):
        """Plot global SHAP feature importance for a given result."""
        df = self.global_importance(result, top_n=top_n)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(df["feature"], df["mean_abs_shap"])
        ax.invert_yaxis()
        ax.set_xlabel("Mean absolute SHAP value")
        ax.set_title("Global SHAP Feature Importance")
        fig.tight_layout()

        if filename:
            out_path = self.visuals_dir / filename
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {out_path}")

        return fig

    def plot_summary(self, result: ShapResult, max_display: int = 15,
        filename: Optional[str] = "shap_summary.png"):
        """SHAP summary plot for fraud class."""
        import shap

        # 1. Clear any existing plots to prevent ghosting/overlapping
        plt.figure()

        # 2. Generate the SHAP plot (shows=False prevents it from blocking execution)
        shap.summary_plot(
            result.positive_class_values(),
            result.X_transformed,
            feature_names=result.feature_names,
            max_display=max_display,
            show=False
        )
        # 3. Capture the current figure object
        fig = plt.gcf()

        if filename:
            out_path = self.visuals_dir / filename
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {out_path}")

        return fig

    def plot_waterfall(self, result: ShapResult, instance_idx: int,
        filename: Optional[str] = "waterfall.png"):
        """Waterfall plot for a single prediction within `result`."""
        import shap

        if self.explainer is None:
            raise RuntimeError("No explainer cached yet -- call compute_shap() at least once first.")

        shap_explanation = self.explainer(result.X_transformed)

        if len(shap_explanation.values.shape) == 3:
            single_explanation = shap_explanation[instance_idx, :, 1]
        else:
            single_explanation = shap_explanation[instance_idx]

        plt.figure()

        shap.plots.waterfall(single_explanation,show=False)

        fig = plt.gcf()

        if filename:
            out_path = self.visuals_dir / filename
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {out_path}")

        return fig

    def plot_force(
        self,
        result: ShapResult,
        instance_idx: int,
        filename: Optional[str] = "shap_force.html",
    ):
        """
        Interactive HTML force plot for a single prediction within `result`.

        Unlike the other plot_* methods this saves/returns an interactive HTML
        widget (via shap.save_html) rather than a matplotlib figure -- it's meant
        to be opened in a browser or embedded in a report, e.g. handing a single
        high-risk transaction to a fraud analyst for review.
        """
        import shap

        shap_values_fraud = result.positive_class_values()
        X_t = result.X_transformed

        row = (
            X_t.iloc[instance_idx] if isinstance(X_t, pd.DataFrame)
            else X_t[instance_idx]
        )

        shap.initjs()
        force_plot = shap.force_plot(
            self._expected_value(),
            shap_values_fraud[instance_idx],
            row,
            feature_names=result.feature_names,
            matplotlib=False,
        )

        if filename:
            out_path = self.visuals_dir / filename
            shap.save_html(str(out_path), force_plot)
            print(f"Saved: {out_path}")

        return force_plot

    def plot_force_static(
        self,
        result: ShapResult,
        instance_idx: int,
        filename: Optional[str] = "shap_force_static.png",
    ):
        """
        Static (matplotlib) force plot for a single prediction -- same explanation
        as plot_force but rendered as a PNG, for slide decks / PDF reports where an
        interactive HTML widget isn't usable.
        """
        import shap

        shap_values_fraud = result.positive_class_values()
        X_t = result.X_transformed

        row = (
            X_t.iloc[instance_idx] if isinstance(X_t, pd.DataFrame)
            else X_t[instance_idx]
        )

        plt.figure()
        shap.force_plot(
            self._expected_value(),
            shap_values_fraud[instance_idx],
            row,
            feature_names=result.feature_names,
            matplotlib=True,
            show=False,
        )
        fig = plt.gcf()

        if filename:
            out_path = self.visuals_dir / filename
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {out_path}")

        return fig

    def plot_decision(
        self,
        result: ShapResult,
        instance_indices: Optional[List[int]] = None,
        top_n: int = 10,
        filename: Optional[str] = "shap_decision.png",
    ):
        """
        Decision plot showing how SHAP contributions accumulate from the base
        value to the final prediction, for several instances at once.

        If `instance_indices` isn't given, picks the top_n highest predicted-risk
        rows in `result` (via the cached estimator's predict_proba when available,
        falling back to summed SHAP contribution). Useful for spotting whether the
        same features repeatedly drive a batch of high-risk transactions.
        """
        import shap

        shap_values_fraud = result.positive_class_values()
        X_t = result.X_transformed

        if instance_indices is None:
            if self.estimator is not None and hasattr(self.estimator, "predict_proba"):
                scores = self.estimator.predict_proba(X_t)[:, 1]
            else:
                scores = shap_values_fraud.sum(axis=1)
            instance_indices = np.argsort(scores)[-top_n:]

        rows = (
            X_t.iloc[instance_indices] if isinstance(X_t, pd.DataFrame)
            else X_t[instance_indices]
        )

        plt.figure()
        shap.decision_plot(
            self._expected_value(),
            shap_values_fraud[instance_indices],
            rows,
            feature_names=result.feature_names,
            show=False,
        )
        fig = plt.gcf()

        if filename:
            out_path = self.visuals_dir / filename
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {out_path}")

        return fig

    def plot_dependence(
        self,
        result: ShapResult,
        feature: str,
        interaction_index: Optional[str] = "auto",
        filename: Optional[str] = None,
    ):
        """
        Dependence plot for one feature: how its raw value relates to its SHAP
        contribution, colored by the feature SHAP detects it interacts with most
        (interaction_index="auto", the default) or a specific feature you name.
        """
        import shap

        if filename is None:
            filename = f"shap_dependence_{feature}.png"

        plt.figure()
        shap.dependence_plot(
            feature,
            result.positive_class_values(),
            result.X_transformed,
            feature_names=result.feature_names,
            interaction_index=interaction_index,
            show=False,
        )
        fig = plt.gcf()

        if filename:
            out_path = self.visuals_dir / filename
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {out_path}")

        return fig