"""Step 9: MLflow logging, on the fake data from conftest.py.

Each test writes to its own temporary mlflow.db, so your real one is never touched.
"""

import mlflow
import pandas as pd
import pytest

from conftest import make_fake_data
from fraud_risk.evaluate import evaluate_run, load_run, rebuild_split
from fraud_risk.predict import load_bundle, predict_transactions
from fraud_risk.tracking import (flat_metrics, flat_params, load_champion, log_run,
                                 register_best, resolve_tracking_uri)


@pytest.fixture
def logged(run_dir, tmp_path):
    """Evaluate the fake run, log it to a temporary MLflow store, return (client, run)."""
    metrics = evaluate_run(run_dir, tune_on="test", save_plot=True)
    pipeline, cfg, split_info = load_run(run_dir)
    cfg.mlflow.tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    cfg.mlflow.experiment_name = "test-experiment"
    _, _, X_test, _ = rebuild_split(cfg, split_info)

    run_id = log_run(run_dir, pipeline, cfg, metrics, X_test.head(20))
    client = mlflow.tracking.MlflowClient()
    return client, client.get_run(run_id), metrics, cfg


def test_relative_sqlite_uri_points_at_repo_root():
    uri = resolve_tracking_uri("sqlite:///mlflow.db")
    assert uri.startswith("sqlite:///") and uri.endswith("/mlflow.db")
    assert uri != "sqlite:///mlflow.db"
    assert resolve_tracking_uri("http://localhost:5000") == "http://localhost:5000"


def test_flat_params_and_metrics(cfg, run_dir):
    params = flat_params(cfg)
    assert params["model"] == "random_forest"
    assert params["model__n_estimators"] == 20
    metrics = flat_metrics(evaluate_run(run_dir, tune_on="test", save_plot=False))
    assert all(isinstance(v, (int, float)) for v in metrics.values())


def test_run_has_params_metrics_and_files(logged):
    client, run, metrics, _ = logged
    assert run.data.params["model"] == "random_forest"
    assert run.data.metrics["pr_auc"] == pytest.approx(metrics["pr_auc"])
    files = {f.path for f in client.list_artifacts(run.info.run_id, "run_folder")}
    assert {"run_folder/config.yaml", "run_folder/metrics.json", "run_folder/pr_curve.png"} <= files


def test_logged_model_loads_and_predicts_probabilities(logged, run_dir):
    _, run, _, cfg = logged
    model = mlflow.pyfunc.load_model(f"runs:/{run.info.run_id}/model")
    pipeline, _, split_info = load_run(run_dir)
    _, _, X_test, _ = rebuild_split(cfg, split_info)
    proba = model.predict(X_test.head(10))
    assert proba.shape == (10, 2)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_nothing_is_registered_by_log_run(logged):
    client, _, _, cfg = logged
    assert client.search_model_versions(f"name='{cfg.mlflow.registered_model_name}'") == []


def _log_with_pr_auc(run_dir, pr_auc, tmp_path):
    """Log the fake run again, pretending its PR-AUC was `pr_auc`."""
    pipeline, cfg, split_info = load_run(run_dir)
    cfg.mlflow.tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    _, _, X_test, _ = rebuild_split(cfg, split_info)
    metrics = evaluate_run(run_dir, tune_on="test", save_plot=False)
    metrics["pr_auc"] = pr_auc
    return {"run_id": log_run(run_dir, pipeline, cfg, metrics, X_test.head(20)), "metrics": metrics}, cfg


def test_only_the_best_model_is_registered_as_champion(run_dir, tmp_path):
    weak, cfg = _log_with_pr_auc(run_dir, 0.50, tmp_path)
    strong, _ = _log_with_pr_auc(run_dir, 0.90, tmp_path)

    version = register_best({"logistic": weak, "random_forest": strong}, cfg)

    client = mlflow.MlflowClient()
    name, alias = cfg.mlflow.registered_model_name, cfg.mlflow.champion_alias
    assert len(client.search_model_versions(f"name='{name}'")) == 1   # the loser is not registered
    champion = client.get_model_version_by_alias(name, alias)
    assert int(champion.version) == int(version.version)
    assert champion.run_id == strong["run_id"]


def test_new_version_only_when_it_beats_the_champion(run_dir, tmp_path):
    first, cfg = _log_with_pr_auc(run_dir, 0.80, tmp_path)
    register_best({"random_forest": first}, cfg)

    worse, _ = _log_with_pr_auc(run_dir, 0.70, tmp_path)
    assert register_best({"xgboost": worse}, cfg) is None             # champion stays

    better, _ = _log_with_pr_auc(run_dir, 0.95, tmp_path)
    version = register_best({"xgboost": better}, cfg)
    champion = mlflow.MlflowClient().get_model_version_by_alias(
        cfg.mlflow.registered_model_name, cfg.mlflow.champion_alias)
    assert int(champion.version) == int(version.version) == 2

def test_champion_scores_like_its_run_folder(run_dir, tmp_path):
    best, cfg = _log_with_pr_auc(run_dir, 0.90, tmp_path)
    register_best({"random_forest": best}, cfg)
    newer, _ = _log_with_pr_auc(run_dir, 0.50, tmp_path)               # newer but worse: must not be used

    champion, folder = load_champion(cfg), load_bundle(run_dir)
    assert champion["model_version"] == 1
    assert champion["run_dir"].name == run_dir.name
    assert champion["metrics"]["pr_auc"] == pytest.approx(folder["metrics"]["pr_auc"])
    for key in ["feature_names", "config", "recommended_threshold"]:
        assert champion[key] == folder[key], key

    X = make_fake_data(n=50, seed=1)
    pd.testing.assert_frame_equal(predict_transactions(X, champion), predict_transactions(X, folder))


def test_load_champion_explains_what_to_do_when_there_is_none(cfg, tmp_path):
    cfg.mlflow.tracking_uri = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    with pytest.raises(RuntimeError, match="run_experiment"):
        load_champion(cfg)