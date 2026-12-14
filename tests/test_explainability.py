"""Step 8 tests: SHAP explanations inside the Risk Scoring Engine.

Same synthetic data as test_pipeline.py (fixtures live in conftest.py).
In the fake data, fraud rows are shifted on V1..V5, so a working model
and explainer must point at those features.

Run from the repo root:
    pytest -q tests/test_explainability.py
"""

import json

import numpy as np
import pytest

from conftest import FEATURES, make_fake_data
from fraud_risk.explain import SHAP_IMPORTANCE_FILE, FraudExplainer, explain_run, global_importance
from fraud_risk.predict import load_bundle
from fraud_risk.risk_scoring import assign_tier, score_one, score_transactions
from fraud_risk.train import load_data, split_data, train_model

SIGNAL = {"V1", "V2", "V3", "V4", "V5"}


@pytest.fixture
def bundle(run_dir):
    return load_bundle(run_dir)


def test_tiers_follow_config_bounds():
    tiers = assign_tier([0, 299, 300, 599, 600, 849, 850, 1000],
                        [0, 300, 600, 850], ["Low", "Medium", "High", "Critical"])
    assert list(tiers) == ["Low", "Low", "Medium", "Medium", "High", "High", "Critical", "Critical"]


def test_shap_values_add_up_to_model_score(bundle):
    """SHAP's core promise: base value + contributions = the model's fraud probability
    (random forest -> probability units)."""
    explainer = FraudExplainer(bundle["pipeline"])
    X = make_fake_data(n=40, seed=3)[FEATURES]
    shap_df = explainer.shap_values(X)

    assert explainer.output_units == "probability"
    assert list(shap_df.columns) == FEATURES and shap_df.shape == (40, 30)
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    np.testing.assert_allclose(explainer.base_value + shap_df.sum(axis=1), proba, atol=1e-6)


def test_explanations_find_the_real_signal(bundle):
    explainer = FraudExplainer(bundle["pipeline"])
    importance = global_importance(explainer.shap_values(make_fake_data(n=300, seed=4)[FEATURES]))
    assert set(importance.index[:5]) & SIGNAL, importance.head(10)
    assert len(set(importance.index[:5]) & SIGNAL) >= 3


def test_score_transactions_adds_risk_and_reasons(bundle):
    df = make_fake_data(n=60, seed=5)
    out = score_transactions(df, bundle, top_k=3)

    for col in ["fraud_probability", "is_fraud_pred", "risk_score", "risk_tier", "top_features", "risk_reason"]:
        assert col in out.columns
    assert list(out.index) == list(df.index)
    assert out["risk_score"].between(0, 1000).all()
    assert set(out["risk_tier"]) <= {"Low", "Medium", "High", "Critical"}
    assert all(len(c) == 3 for c in out["top_features"])

    first = out["top_features"].iloc[0]
    shap_abs = [abs(c["shap_value"]) for c in first]
    assert shap_abs == sorted(shap_abs, reverse=True)       # largest contribution first
    assert first[0]["feature"] in FEATURES
    assert first[0]["value"] == pytest.approx(df[first[0]["feature"]].iloc[0], abs=1e-4)  # raw, unscaled value


def test_min_risk_score_skips_low_rows(bundle):
    out = score_transactions(make_fake_data(n=60, seed=6), bundle, min_risk_score=500)
    low = out["risk_score"] < 500
    assert all(c == [] for c in out.loc[low, "top_features"])
    assert (out.loc[low, "risk_reason"] == "").all()
    assert all(len(c) > 0 for c in out.loc[~low, "top_features"])


def test_explain_can_be_switched_off(bundle):
    out = score_transactions(make_fake_data(n=10, seed=7), bundle, explain=False)
    assert "top_features" not in out.columns and "risk_score" in out.columns


def test_score_one_is_json_ready(bundle):
    df = make_fake_data(n=200, seed=8)
    fraud_row = df[df["Class"] == 1].iloc[0][FEATURES].to_dict()
    result = score_one(fraud_row, bundle, top_k=5)

    json.dumps(result)  # must serialise as-is for an API
    assert len(result["top_features"]) == 5
    assert result["risk_tier"] in {"Low", "Medium", "High", "Critical"}
    assert result["explanation_units"] == "probability"
    increases = [c["feature"] for c in result["top_features"] if c["direction"] == "increases_risk"]
    assert set(increases) & SIGNAL  # a fraud row is pushed up by the shifted features


def test_explain_run_writes_importance_file(run_dir):
    summary = explain_run(run_dir, sample_size=200, save_plot=False)
    saved = json.loads((run_dir / SHAP_IMPORTANCE_FILE).read_text())
    assert saved == summary
    assert saved["n_rows_explained"] == 200
    assert set(saved["mean_abs_shap"]) == set(FEATURES)
    assert len(set(saved["top_10_features"][:5]) & SIGNAL) >= 3


@pytest.mark.parametrize("model_name", ["logistic", "xgboost"])
def test_other_models_explain_in_log_odds(cfg, model_name):
    """Logistic and XGBoost explain the raw margin (log-odds): base + contributions = margin."""
    if model_name == "xgboost":
        pytest.importorskip("xgboost")
    split = split_data(load_data(cfg), cfg)
    pipeline = train_model(model_name, cfg, split)
    explainer = FraudExplainer(pipeline)
    X = split.X_test.iloc[:50]
    shap_df = explainer.shap_values(X)

    assert explainer.output_units == "log_odds"
    model, Xt = pipeline.named_steps["model"], explainer.transform(X).to_numpy()
    if model_name == "logistic":
        margin = model.decision_function(Xt)
    else:
        margin = model.predict(Xt, output_margin=True)
    np.testing.assert_allclose(explainer.base_value + shap_df.sum(axis=1), margin, atol=1e-3)
