"""Step 8 - Risk Scoring Engine with SHAP explanations.

Turns model output into a transaction-level risk assessment:

    fraud_probability   model score 0..1                       (from predict.py)
    is_fraud_pred       0/1 at the chosen threshold            (from predict.py)
    risk_score          fraud_probability x score_scale (0..1000)
    risk_tier           Low / Medium / High / Critical from config tiers
    top_features        the top_k SHAP contributions (list of dicts)
    risk_reason         the same, as one readable string

    from fraud_risk.predict import load_bundle
    from fraud_risk.risk_scoring import score_transactions, score_one

    bundle = load_bundle()                            # the champion, or pass a run folder
    scored = score_transactions(df, bundle)           # batch DataFrame
    result = score_one({"Time": 0, "V1": -1.36, ..., "Amount": 149.62}, bundle)

Command line (batch-score a CSV, explanations included):
    python -m fraud_risk.risk_scoring --input data/raw/sample.csv --output data/scored/scored_transactions.csv
    python -m fraud_risk.risk_scoring --input ... --top-k 5 --min-risk-score 300
    python -m fraud_risk.risk_scoring --input ... --no-explain

Settings come from the run's config.yaml (risk_scoring + explainability), so a
model is always scored with the tiers it was trained with. CLI flags override.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from .config import ExplainabilityConfig
from .explain import FraudExplainer, format_reason
from .predict import CHAMPION, load_bundle, predict_transactions, to_frame, validate_input

# ---------------------------------------------------------------------------
# Settings from the bundle
# ---------------------------------------------------------------------------

def scoring_settings(bundle: Dict[str, Any]) -> Dict[str, Any]:
    rs = bundle["config"]["risk_scoring"]
    return {"score_scale": int(rs["score_scale"]), **rs["tiers"]}


def explain_settings(bundle: Dict[str, Any]) -> ExplainabilityConfig:
    """Explainability block of the run's config; defaults if the run predates Step 8."""
    return ExplainabilityConfig(**(bundle["config"].get("explainability") or {}))


def get_explainer(bundle: Dict[str, Any]) -> FraudExplainer:
    """Build the SHAP explainer once and cache it inside the bundle."""
    if bundle.get("explainer") is None:
        bundle["explainer"] = FraudExplainer(bundle["pipeline"])
    return bundle["explainer"]


# ---------------------------------------------------------------------------
# Scores and tiers
# ---------------------------------------------------------------------------

def to_risk_score(proba, score_scale: int = 1000) -> np.ndarray:
    return np.rint(np.asarray(proba, dtype=float) * score_scale).astype(int)


def assign_tier(scores, thresholds, labels) -> np.ndarray:
    """thresholds are inclusive lower bounds: [0, 300, 600, 850] ->
    0-299 Low, 300-599 Medium, 600-849 High, 850+ Critical."""
    idx = np.searchsorted(np.asarray(thresholds), np.asarray(scores), side="right") - 1
    return np.asarray(labels, dtype=object)[np.clip(idx, 0, len(labels) - 1)]


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------

def score_transactions(
    df,
    bundle: Dict[str, Any],
    threshold: Optional[float] = 0.5,
    explain: Optional[bool] = None,
    top_k: Optional[int] = None,
    min_risk_score: Optional[int] = None,
) -> pd.DataFrame:
    """Score transactions and attach SHAP reasons.

    explain / top_k / min_risk_score default to the run's config (explainability block).
    Rows below min_risk_score get an empty explanation (saves time on big batches,
    where most rows are clearly legit).
    Returns a DataFrame with the same index as the input.
    """
    ex_cfg = explain_settings(bundle)
    explain = ex_cfg.enabled if explain is None else explain
    top_k = top_k or ex_cfg.top_k
    min_risk_score = ex_cfg.min_risk_score if min_risk_score is None else min_risk_score

    frame = to_frame(df)
    X = validate_input(frame, bundle["feature_names"])
    out = predict_transactions(X, bundle, threshold)

    s = scoring_settings(bundle)
    out["risk_score"] = to_risk_score(out["fraud_probability"], s["score_scale"])
    out["risk_tier"] = assign_tier(out["risk_score"], s["thresholds"], s["labels"])
    out["risk_color"] = out["risk_tier"].map(dict(zip(s["labels"], s["colors"])))

    if not explain:
        return out

    out["top_features"] = [[] for _ in range(len(out))]
    out["risk_reason"] = ""
    mask = (out["risk_score"] >= min_risk_score).to_numpy()
    if mask.any():
        X_explain = X.loc[mask]
        contributions = get_explainer(bundle).top_contributions(X_explain, top_k=top_k)
        out.loc[mask, "top_features"] = pd.Series(contributions, index=X_explain.index)
        out.loc[mask, "risk_reason"] = [format_reason(c) for c in contributions]
    return out


def score_one(transaction: Mapping, bundle: Dict[str, Any], threshold: Optional[float] = 0.5,
              top_k: Optional[int] = None) -> Dict[str, Any]:
    """One transaction as a dict in, one JSON-ready risk assessment out.
    Always explained (min_risk_score is ignored for a single transaction).
    This is the shape a FastAPI endpoint will return later."""
    row = score_transactions(transaction, bundle, threshold, explain=True, top_k=top_k,
                             min_risk_score=0).iloc[0]
    explainer = get_explainer(bundle)
    return {
        "fraud_probability": float(row["fraud_probability"]),
        "is_fraud_pred": int(row["is_fraud_pred"]),
        "risk_score": int(row["risk_score"]),
        "risk_tier": str(row["risk_tier"]),
        "risk_color": str(row["risk_color"]),
        "top_features": row["top_features"],
        "risk_reason": row["risk_reason"],
        "explanation_units": explainer.output_units,
        "base_value": round(explainer.base_value, 6),
        "model_run": Path(bundle["run_dir"]).name,
    }


def flatten_for_csv(scored: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """top_features (a list per row) -> top_feature_1, top_feature_1_shap, ... columns."""
    flat = scored.drop(columns=["top_features"])
    for k in range(top_k):
        name = [c[k]["feature"] if len(c) > k else None for c in scored["top_features"]]
        val = [c[k]["shap_value"] if len(c) > k else np.nan for c in scored["top_features"]]
        flat[f"top_feature_{k + 1}"] = name
        flat[f"top_feature_{k + 1}_shap"] = val
    return flat


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Risk-score transactions with SHAP explanations.")
    p.add_argument("--input", required=True, help="CSV with Time, V1..V28, Amount")
    p.add_argument("--output", default="data/scored/scored_transactions.csv")
    p.add_argument("--bundle", default=CHAMPION, help="champion (default), a run folder, or artifacts/ (newest run)")
    p.add_argument("--threshold", default="0.5", help="A number, or 'recommended' to use metrics.json")
    p.add_argument("--top-k", type=int, default=None, help="Features per transaction (default from config)")
    p.add_argument("--min-risk-score", type=int, default=None, help="Only explain rows scoring >= this")
    p.add_argument("--no-explain", action="store_true", help="Risk scores only, skip SHAP")
    p.add_argument("--limit", type=int, default=None, help="Score only the first N rows (quick tests)")
    a = p.parse_args()

    bundle = load_bundle(a.bundle)
    threshold = None if a.threshold == "recommended" else float(a.threshold)
    df = pd.read_csv(a.input, nrows=a.limit)

    scored = score_transactions(df, bundle, threshold, explain=not a.no_explain,
                                top_k=a.top_k, min_risk_score=a.min_risk_score)
    if "top_features" in scored:
        top_k = a.top_k or explain_settings(bundle).top_k
        scored = flatten_for_csv(scored, top_k)

    result = pd.concat([df.drop(columns=bundle["feature_names"], errors="ignore"), scored], axis=1)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)

    print(f"Scored {len(result):,} rows with {bundle['run_dir'].name} -> {out}")
    print("Risk tiers:", json.dumps(result["risk_tier"].value_counts().to_dict()))
    if "risk_reason" in result:
        top = result.sort_values("risk_score", ascending=False).head(5)
        print("\nTop 5 riskiest transactions:")
        print(top[["risk_score", "risk_tier", "risk_reason"]].to_string())


if __name__ == "__main__":
    main()
