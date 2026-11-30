"""Smoke tests for the modular pipeline.

They use a small synthetic dataset with the same columns as creditcard.csv,
so they run in seconds and don't need the 150 MB file (works on GitHub CI too).

Run from the repo root:
    pip install pytest
    pytest -q
"""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_risk.config import PROJECT_ROOT, load_config
from fraud_risk.evaluate import evaluate_run
from fraud_risk.predict import load_bundle, predict_one, predict_transactions
from fraud_risk.train import MODEL_FILE, load_data, save_run, split_data, train_model

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def make_fake_data(n=3000, fraud_rate=0.03, seed=0) -> pd.DataFrame:
    """Same schema as the Kaggle data; fraud rows are shifted so the model can learn them."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, 28))
    X[y == 1, :5] += 2.5
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172800, n)))
    df["Amount"] = rng.exponential(80, n).round(2)
    df["Class"] = y
    return df


@pytest.fixture
def cfg(tmp_path):
    """The real config, pointed at the fake data, with a small fast forest."""
    data_path = tmp_path / "creditcard.csv"
    make_fake_data().to_csv(data_path, index=False)

    with open(PROJECT_ROOT / "configs" / "train_config.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["paths"]["raw_data"] = str(data_path)
    raw["selected_model"] = "random_forest"
    raw["models"]["random_forest"]["n_estimators"] = 20

    cfg_path = tmp_path / "config.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f)
    return load_config(cfg_path)


@pytest.fixture
def run_dir(cfg, tmp_path):
    split = split_data(load_data(cfg), cfg)
    pipeline = train_model("random_forest", cfg, split)
    return save_run(pipeline, cfg, "random_forest", split, artifacts_dir=tmp_path / "artifacts")


def test_split_is_stratified_and_reproducible(cfg):
    df = load_data(cfg)
    a, b = split_data(df, cfg), split_data(df, cfg)
    assert list(a.X_test.index) == list(b.X_test.index)  # same seed -> same rows
    assert len(a.X_test) == pytest.approx(len(df) * cfg.split.test_size, abs=1)
    assert a.y_train.mean() == pytest.approx(a.y_test.mean(), abs=0.01)
    assert not set(a.X_train.index) & set(a.X_test.index)  # no overlap


def test_training_is_deterministic(cfg):
    split = split_data(load_data(cfg), cfg)
    p1 = train_model("random_forest", cfg, split).predict_proba(split.X_test)[:, 1]
    p2 = train_model("random_forest", cfg, split).predict_proba(split.X_test)[:, 1]
    np.testing.assert_array_equal(p1, p2)


def test_run_folder_has_all_artifacts(run_dir):
    for name in [MODEL_FILE, "config.yaml", "split.json"]:
        assert (run_dir / name).exists(), name
    split_info = json.loads((run_dir / "split.json").read_text())
    assert split_info["feature_names"] == FEATURES


def test_evaluate_writes_metric_keys(run_dir):
    metrics = evaluate_run(run_dir, tune_on="test", save_plot=False)  # tune_on=test only to keep the test fast
    saved = json.loads((run_dir / "metrics.json").read_text())
    assert saved == metrics
    for key in ["pr_auc", "roc_auc", "default_threshold", "tuned_threshold", "recommended_threshold"]:
        assert key in metrics
    for key in ["threshold", "precision", "recall", "f1", "confusion_matrix"]:
        assert key in metrics["default_threshold"]
    assert 0 <= metrics["pr_auc"] <= 1
    assert metrics["pr_auc"] > 0.5  # fake fraud is easy to separate; catches a broken pipeline


def test_predict_batch_and_single(run_dir):
    bundle = load_bundle(run_dir)
    df = make_fake_data(n=50, seed=1)

    out = predict_transactions(df, bundle)  # extra "Class" column is ignored
    assert list(out.columns) == ["fraud_probability", "is_fraud_pred"]
    assert len(out) == 50 and list(out.index) == list(df.index)
    assert out["fraud_probability"].between(0, 1).all()
    assert set(out["is_fraud_pred"]) <= {0, 1}

    one = predict_one(df[FEATURES].iloc[0].to_dict(), bundle)
    assert one["fraud_probability"] == pytest.approx(out["fraud_probability"].iloc[0])


def test_predict_rejects_bad_input(run_dir):
    bundle = load_bundle(run_dir)
    df = make_fake_data(n=5, seed=2)
    with pytest.raises(ValueError, match="Missing"):
        predict_transactions(df.drop(columns=["V3"]), bundle)
    bad = df.astype({"Amount": object})
    bad.loc[0, "Amount"] = "abc"
    with pytest.raises(ValueError, match="Non-numeric"):
        predict_transactions(bad, bundle)
