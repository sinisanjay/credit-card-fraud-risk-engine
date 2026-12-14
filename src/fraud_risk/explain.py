"""Step 8 - SHAP explanations for a saved model pipeline.

Two levels of explanation:

    Local (one transaction)   "why did THIS transaction get a high score?"
        FraudExplainer.top_contributions(X, top_k=3)
        -> for each row, the features that pushed the score up or down the most.
        Used by risk_scoring.py so every risk score carries its reasons.

    Global (the whole model)  "which features drive the model overall?"
        python -m fraud_risk.explain            # newest run in artifacts/
        -> writes shap_importance.json (+ shap_summary.png) into the run folder,
           next to metrics.json. MLflow (Stage 2) will log these files as-is.

How it works with our pipeline (preprocessor -> SMOTE -> model):
    SHAP must explain the MODEL, and the model only sees preprocessed columns
    (Time and Amount scaled). So we run the fitted preprocessor first, then
    explain the model on its output. SMOTE is a training-only step and is skipped.
    Feature names stay the same after preprocessing (Time, Amount, V1..V28), so
    each SHAP value maps straight back to a raw input column.

Explainer per model type:
    random_forest  -> shap.TreeExplainer, contributions in PROBABILITY units
                      (base value + sum of contributions = fraud_probability)
    xgboost        -> shap.TreeExplainer, contributions in LOG-ODDS units
    logistic       -> shap.LinearExplainer, contributions in LOG-ODDS units
                      (background = all-zero row = the mean of the scaled training data)
    The unit is stored in FraudExplainer.output_units so reports can say which one it is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .preprocess import output_feature_names

SHAP_IMPORTANCE_FILE = "shap_importance.json"
SHAP_PLOT_FILE = "shap_summary.png"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fraud_class(values) -> np.ndarray:
    """SHAP returns different shapes depending on model and version:
    a list [class0, class1], an array (rows, features, 2), or (rows, features).
    Always return (rows, features) for the fraud class (1)."""
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return values


def _fraud_base_value(expected_value) -> float:
    ev = np.atleast_1d(np.asarray(expected_value, dtype=float))
    return float(ev[1] if ev.size == 2 else ev[0])


def _xgboost_bias(model, n_features: int) -> float:
    """Base value straight from XGBoost. Some shap + xgboost>=3 combinations report
    expected_value=0 even though the model has a non-zero bias; the per-feature
    SHAP values are still correct, only the base value is off. XGBoost's own
    pred_contribs puts the true bias in its last column."""
    import xgboost as xgb

    contribs = model.get_booster().predict(xgb.DMatrix(np.zeros((1, n_features))), pred_contribs=True)
    return float(contribs[0, -1])


def _build_explainer(model, n_features: int):
    """Pick the right (fast, exact) SHAP explainer for the model type."""
    import shap  # imported here so the rest of the package works without shap installed

    name = type(model).__name__
    if name in {"RandomForestClassifier", "ExtraTreesClassifier", "DecisionTreeClassifier"}:
        return shap.TreeExplainer(model), "probability"
    if name in {"XGBClassifier", "LGBMClassifier"}:
        return shap.TreeExplainer(model), "log_odds"
    if name == "LogisticRegression":
        background = np.zeros((1, n_features))  # scaled features have mean 0
        return shap.LinearExplainer(model, shap.maskers.Independent(background)), "log_odds"
    raise ValueError(f"No SHAP explainer configured for model type {name}")


# ---------------------------------------------------------------------------
# The explainer
# ---------------------------------------------------------------------------

class FraudExplainer:
    """Wraps a fitted pipeline and explains its fraud score with SHAP.

    Build it once and reuse it: creating the explainer is the slow part.
    """

    def __init__(self, pipeline):
        steps = pipeline.named_steps
        if "preprocessor" not in steps or "model" not in steps:
            raise ValueError("Pipeline must have 'preprocessor' and 'model' steps (see train.build_pipeline)")
        self.preprocessor = steps["preprocessor"]
        self.model = steps["model"]
        self.feature_names: List[str] = output_feature_names(self.preprocessor)
        self.explainer, self.output_units = _build_explainer(self.model, len(self.feature_names))
        self.base_value = _fraud_base_value(self.explainer.expected_value)
        if type(self.model).__name__ == "XGBClassifier":
            self.base_value = _xgboost_bias(self.model, len(self.feature_names))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Raw features -> what the model actually sees (scaled), with column names."""
        return pd.DataFrame(self.preprocessor.transform(X), columns=self.feature_names, index=X.index)

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """One SHAP value per row and feature, for the fraud class.

        Positive = pushes the transaction towards fraud, negative = towards legit.
        Columns are in raw input order (Time, V1..V28, Amount)."""
        Xt = self.transform(X)
        values = _fraud_class(self.explainer.shap_values(Xt.to_numpy()))
        return pd.DataFrame(values, columns=self.feature_names, index=X.index)[list(X.columns)]

    def top_contributions(self, X: pd.DataFrame, top_k: int = 3,
                          shap_df: Optional[pd.DataFrame] = None) -> List[List[Dict]]:
        """For each row, the top_k features with the largest |SHAP value|.

        Each item: {"feature", "value" (raw input), "shap_value", "direction"}.
        Pass shap_df if you already computed shap_values(X) to avoid doing it twice.
        """
        if shap_df is None:
            shap_df = self.shap_values(X)
        top_k = min(top_k, shap_df.shape[1])
        values = shap_df.to_numpy()
        order = np.argsort(-np.abs(values), axis=1, kind="stable")[:, :top_k]
        cols = list(shap_df.columns)
        raw = X[cols].to_numpy()

        result = []
        for i, idx in enumerate(order):
            result.append([
                {
                    "feature": cols[j],
                    "value": round(float(raw[i, j]), 4),
                    "shap_value": round(float(values[i, j]), 6),
                    "direction": "increases_risk" if values[i, j] > 0 else "decreases_risk",
                }
                for j in idx
            ])
        return result


def format_reason(contributions: List[Dict]) -> str:
    """Readable one-liner for a CSV or a dashboard, e.g.
    'V14=-8.21 (+0.312), V4=4.51 (+0.120), Amount=1.0 (-0.004)'"""
    return ", ".join(f"{c['feature']}={c['value']:g} ({c['shap_value']:+.3f})" for c in contributions)


def global_importance(shap_df: pd.DataFrame) -> pd.Series:
    """Mean |SHAP value| per feature, largest first: the model-level ranking."""
    return shap_df.abs().mean().sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Model-level summary written into the run folder
# ---------------------------------------------------------------------------

def explain_run(run_dir=None, sample_size: Optional[int] = None, save_plot: bool = True) -> Dict:
    """Compute global SHAP importance on a sample of the run's TEST rows and
    save shap_importance.json (+ shap_summary.png) in the run folder."""
    from .config import set_global_seed
    from .evaluate import latest_run, load_run, rebuild_split

    run_dir = Path(run_dir) if run_dir else latest_run()
    pipeline, cfg, split_info = load_run(run_dir)
    set_global_seed(cfg.seed)
    sample_size = sample_size or cfg.explainability.global_sample_size

    _, _, X_test, y_test = rebuild_split(cfg, split_info)
    #X = X_test.sample(n=min(sample_size, len(X_test)), random_state=cfg.seed)
    fraud_idx = y_test[y_test == 1].index
    legit = X_test.drop(fraud_idx)
    n_legit = max(sample_size - len(fraud_idx), 0)
    X = pd.concat([X_test.loc[fraud_idx], legit.sample(n=min(n_legit, len(legit)), random_state=cfg.seed)])    
    print(f"Explaining {len(X):,} test rows of {run_dir.name} with SHAP ...")

    explainer = FraudExplainer(pipeline)
    shap_df = explainer.shap_values(X)
    importance = global_importance(shap_df)

    summary = {
        "run": run_dir.name,
        "model": cfg.selected_model,
        "explainer": type(explainer.explainer).__name__,
        "output_units": explainer.output_units,
        "base_value": round(explainer.base_value, 6),
        "n_rows_explained": int(len(X)),
        "n_fraud_in_sample": int(y_test.loc[X.index].sum()),
        "mean_abs_shap": {k: round(float(v), 6) for k, v in importance.items()},
        "top_10_features": list(importance.index[:10]),
    }
    with open(run_dir / SHAP_IMPORTANCE_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if save_plot:
        _save_importance_plot(importance, summary, run_dir / SHAP_PLOT_FILE)

    print("Top 10 features by mean |SHAP|:")
    print(importance.head(10).round(4).to_string())
    print(f"Saved {run_dir / SHAP_IMPORTANCE_FILE}")
    return summary


def _save_importance_plot(importance: pd.Series, summary: Dict, path: Path, top_n: int = 15) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = importance.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.index, top.values)
    ax.set_xlabel(f"mean |SHAP value| ({summary['output_units']})")
    ax.set_title(f"Top {top_n} features - {summary['model']} ({summary['n_rows_explained']:,} test rows)")
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Write model-level SHAP importance into a run folder.")
    p.add_argument("--run", default=None, help="Run folder (default: newest in artifacts/)")
    p.add_argument("--sample", type=int, default=None, help="Test rows to explain (default from config)")
    p.add_argument("--no-plot", action="store_true")
    a = p.parse_args()
    explain_run(a.run, a.sample, not a.no_plot)


if __name__ == "__main__":
    main()
