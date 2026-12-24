"""Step 9 - One command: for each model, train -> evaluate -> explain -> log to
MLflow, then register only the best one.

Run from the repo root:
    python -m fraud_risk.run_experiment                       # all models in mlflow.compare_models
    python -m fraud_risk.run_experiment --tune-on test        # fast, optimistic threshold
    python -m fraud_risk.run_experiment --models xgboost      # just one model (still must beat the champion)
    python -m fraud_risk.run_experiment --no-mlflow           # same pipeline, nothing logged

Then look at the runs:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import argparse
from typing import List, Optional

from .config import load_config
from .evaluate import evaluate_run, load_run
from .explain import explain_run
from .train import run as train_run


def run_one(config_path: Optional[str], model_name: str, tune_on: str,
            use_mlflow: bool, use_shap: bool) -> dict:
    """Train, evaluate and explain one model, and log it as one MLflow run."""
    run_dir, pipeline, split = train_run(config_path, model_name)
    _, cfg, _ = load_run(run_dir)  # the config exactly as saved with this run

    metrics = evaluate_run(run_dir, tune_on=tune_on)

    if use_shap and cfg.explainability.enabled:
        explain_run(run_dir)

    result = {"run_dir": run_dir, "metrics": metrics, "run_id": None}
    if use_mlflow and cfg.mlflow.enabled:
        from .tracking import log_run  # only import MLflow when it is used

        result["run_id"] = log_run(run_dir, pipeline, cfg, metrics, split.X_test.head(100))
        print(f"Logged {model_name} to MLflow, run id {result['run_id']}")
    return result


def run_experiment(config_path: Optional[str] = None, models: Optional[List[str]] = None,
                   tune_on: str = "cv", use_mlflow: bool = True, use_shap: bool = True) -> dict:
    cfg = load_config(config_path)
    models = models or cfg.mlflow.compare_models

    runs = {}
    for name in models:
        print(f"\n===== {name} =====")
        runs[name] = run_one(config_path, name, tune_on, use_mlflow, use_shap)

    version = None
    if use_mlflow and cfg.mlflow.enabled and cfg.mlflow.register_best:
        from .tracking import register_best

        version = register_best(runs, cfg)
    return {"runs": runs, "registered_version": version}


def main():
    p = argparse.ArgumentParser(description="Train, evaluate and log each model to MLflow; register the best.")
    p.add_argument("--config", default=None, help="YAML config (default configs/train_config.yaml)")
    p.add_argument("--models", nargs="+", default=None,
                   help="Models to compare (default: mlflow.compare_models in the config)")
    p.add_argument("--tune-on", choices=["cv", "test"], default="cv")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--no-shap", action="store_true")
    a = p.parse_args()
    run_experiment(a.config, a.models, a.tune_on, not a.no_mlflow, not a.no_shap)


if __name__ == "__main__":
    main()