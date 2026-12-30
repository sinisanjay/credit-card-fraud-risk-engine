"""Step 6 - Reusable inference. Never retrains or refits anything.

    from fraud_risk.predict import load_bundle, predict_transactions, predict_one

    bundle = load_bundle()                            # the champion, or pass a run folder
    predict_transactions(df, bundle)                  # batch DataFrame
    predict_transactions(df, bundle, threshold=bundle["recommended_threshold"])
    predict_one({"Time": 0, "V1": -1.36, ..., "Amount": 149.62}, bundle)

Command line (batch-score a CSV):
    python -m fraud_risk.predict --input data/new_transactions.csv --output data/scored/predictions.csv

Note on "fraud_probability": it is the model's predict_proba score. Because
SMOTE oversampled fraud during training, it is a good ranking score but is
higher than the true real-world fraud rate (not calibrated). Use it with a
threshold, not as a literal probability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Union

import numpy as np
import pandas as pd
import yaml

from .train import MODEL_FILE, load_pipeline

DEFAULT_ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
CHAMPION = "champion"  # load the registered champion from MLflow instead of a folder


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_bundle(bundle_path: Union[str, Path] = CHAMPION) -> Dict[str, Any]:
    """Load everything needed to predict.

    bundle_path can be "champion" (the registered model in MLflow, the default),
    a run folder, or the artifacts/ folder (newest run is used).
    """
    if bundle_path == CHAMPION:
        from .tracking import load_champion  # only import MLflow when it is used

        return load_champion()

    path = Path(bundle_path)
    if not (path / MODEL_FILE).exists():
        runs = sorted(p for p in path.glob("*") if (p / MODEL_FILE).exists()) if path.is_dir() else []
        if not runs:
            raise FileNotFoundError(f"No {MODEL_FILE} found in {path} or its sub-folders. Train a model first.")
        path = runs[-1]

    with open(path / "split.json", encoding="utf-8") as f:
        split_info = json.load(f)
    with open(path / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    metrics = None
    if (path / "metrics.json").exists():
        with open(path / "metrics.json", encoding="utf-8") as f:
            metrics = json.load(f)

    return {
        "pipeline": load_pipeline(path),
        "feature_names": split_info["feature_names"],
        "config": config,
        "metrics": metrics,
        "recommended_threshold": (metrics or {}).get("recommended_threshold", 0.5),
        "run_dir": path,
    }


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def to_frame(data: Union[pd.DataFrame, pd.Series, Mapping, Iterable[Mapping]]) -> pd.DataFrame:
    """Accept a DataFrame, one row as a Series or dict, or a list of dicts."""
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, pd.Series):
        return data.to_frame().T
    if isinstance(data, Mapping):
        return pd.DataFrame([data])
    return pd.DataFrame(list(data))


def validate_input(df: pd.DataFrame, feature_names) -> pd.DataFrame:
    """Check columns and types up front; return features in training order."""
    if len(df) == 0:
        raise ValueError("No rows to score.")
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} required column(s): {missing}")

    X = df[list(feature_names)]  # extra columns (ids, Class, ...) are ignored, order is fixed
    bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if bad:
        try:
            X = X.apply(pd.to_numeric)
        except (ValueError, TypeError):
            raise ValueError(f"Non-numeric values in column(s): {bad}") from None
    X = X.astype(float)

    if np.isinf(X.to_numpy()).any():
        raise ValueError("Input contains infinite values.")
    return X


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict_transactions(df, bundle: Dict[str, Any], threshold: Optional[float] = 0.5) -> pd.DataFrame:
    """Score one or many transactions.

    Returns a DataFrame with the same index as the input and columns:
        fraud_probability   model score between 0 and 1
        is_fraud_pred       1 if fraud_probability >= threshold, else 0
    threshold=None uses the threshold recommended by evaluate.py (or 0.5).
    """
    if threshold is None:
        threshold = bundle["recommended_threshold"]
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    X = validate_input(to_frame(df), bundle["feature_names"])
    proba = bundle["pipeline"].predict_proba(X)[:, 1]  # predict only: SMOTE is skipped, nothing refits
    return pd.DataFrame(
        {"fraud_probability": np.round(proba, 6), "is_fraud_pred": (proba >= threshold).astype(int)},
        index=X.index,
    )


def predict_one(transaction: Mapping, bundle: Dict[str, Any], threshold: Optional[float] = 0.5) -> Dict:
    """Convenience wrapper for a single transaction given as a dict."""
    row = predict_transactions(transaction, bundle, threshold).iloc[0]
    return {"fraud_probability": float(row["fraud_probability"]), "is_fraud_pred": int(row["is_fraud_pred"])}


def main():
    p = argparse.ArgumentParser(description="Score transactions with a saved model.")
    p.add_argument("--input", required=True, help="CSV with Time, V1..V28, Amount")
    p.add_argument("--output", default="data/scored/predictions.csv")
    p.add_argument("--bundle", default=CHAMPION, help="champion (default), a run folder, or artifacts/ (newest run)")
    p.add_argument("--threshold", default="0.5", help="A number, or 'recommended' to use metrics.json")
    a = p.parse_args()

    bundle = load_bundle(a.bundle)
    threshold = None if a.threshold == "recommended" else float(a.threshold)
    df = pd.read_csv(a.input)
    result = pd.concat([df.drop(columns=bundle["feature_names"], errors="ignore"),
                        predict_transactions(df, bundle, threshold)], axis=1)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    print(f"Scored {len(result):,} rows with {bundle['run_dir'].name}; "
          f"{int(result['is_fraud_pred'].sum()):,} flagged -> {out}")


if __name__ == "__main__":
    main()
