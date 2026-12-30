"""Step 9 - Log a finished run folder to MLflow.

train.py, evaluate.py and explain.py already write everything into the run
folder. This module copies that run into MLflow so runs can be compared in
the MLflow UI:

    params     model hyperparameters, sampler, split, seed, threshold
    metrics    PR-AUC, ROC-AUC, precision / recall / F1 at both thresholds
    artifacts  config.yaml, metrics.json, pr_curve.png, shap_importance.json,
               shap_summary.png (the files in the run folder)
    model      the fitted pipeline (preprocessor + model)

All models go into ONE experiment, one run per model, so the MLflow UI can
compare them. Only the best run is registered (register_best): it becomes a
new version of fraud-risk-model and gets the "champion" alias, but only if it
beats the current champion on evaluation.primary_metric (pr_auc).

Nothing in train.py or evaluate.py has to change for this.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Any

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from .config import PROJECT_ROOT, TrainConfig, load_config

# Small files from the run folder that are worth keeping next to the MLflow run.
# model_pipeline.joblib is left out: the model is logged with log_model instead.
ARTIFACT_FILES = ["config.yaml", "metrics.json", "pr_curve.png", "shap_importance.json", "shap_summary.png"]


def resolve_tracking_uri(uri: str) -> str:
    """Make a relative sqlite path point at the repo root, whatever folder you run from."""
    prefix = "sqlite:///"
    if uri.startswith(prefix):
        path = Path(uri[len(prefix):])
        if not path.is_absolute():
            return prefix + (PROJECT_ROOT / path).as_posix()
    return uri


def setup_mlflow(cfg: TrainConfig) -> None:
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg.mlflow.tracking_uri))
    mlflow.set_experiment(cfg.mlflow.experiment_name)


def flat_params(cfg: TrainConfig) -> Dict:
    """One flat dict of the settings that define this run."""
    params = {
        "model": cfg.selected_model,
        "seed": cfg.seed,
        "test_size": cfg.split.test_size,
        "stratify": cfg.split.stratify,
        "sampler": cfg.sampler.name if cfg.sampler.enabled else "none",
        "decision_threshold": cfg.evaluation.decision_threshold,
    }
    if cfg.sampler.enabled:
        params["sampler_k_neighbors"] = cfg.sampler.k_neighbors
        params["sampler_strategy"] = cfg.sampler.sampling_strategy
    for key, value in cfg.model_params(cfg.selected_model).items():
        params[f"model__{key}"] = value
    return params


def flat_metrics(metrics: Dict) -> Dict:
    """Pick the numbers out of metrics.json (MLflow metrics must be plain numbers)."""
    out = {
        "pr_auc": metrics["pr_auc"],
        "roc_auc": metrics["roc_auc"],
        "recommended_threshold": metrics["recommended_threshold"],
    }
    for prefix, key in [("default", "default_threshold"), ("tuned", "tuned_threshold")]:
        t = metrics[key]
        for name in ("precision", "recall", "f1"):
            out[f"{prefix}_{name}"] = t[name]
        out[f"{prefix}_false_positives"] = t["confusion_matrix"]["fp"]
        out[f"{prefix}_false_negatives"] = t["confusion_matrix"]["fn"]
    return out


def trusted_types(pipeline) -> list:
    """Class names inside our own pipeline that skops does not trust by default.

    MLflow 3 saves sklearn models with skops, a safer format than pickle: when
    a model is loaded, skops refuses any class it was not told to trust. We
    built this pipeline ourselves, so we list its classes as trusted.
    """
    import skops.io as sio

    return sio.get_untrusted_types(data=sio.dumps(pipeline))


def log_run(run_dir, pipeline, cfg: TrainConfig, metrics: Dict, X_sample: pd.DataFrame) -> str:
    """Log one run folder to MLflow and return the MLflow run id."""
    run_dir = Path(run_dir)
    setup_mlflow(cfg)

    with mlflow.start_run(run_name=run_dir.name) as run:
        mlflow.set_tags({"run_folder": run_dir.name, "model_type": cfg.selected_model})
        mlflow.log_params(flat_params(cfg))
        mlflow.log_metrics(flat_metrics(metrics))

        for name in ARTIFACT_FILES:
            if (run_dir / name).exists():
                mlflow.log_artifact(str(run_dir / name), artifact_path="run_folder")

        # The signature records the input columns and output shape, so MLflow
        # can check the columns when the model is loaded and used later.
        signature = infer_signature(X_sample, pipeline.predict_proba(X_sample))
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=X_sample.head(5),
            pyfunc_predict_fn="predict_proba",  # serving returns fraud probabilities, not 0/1
            skops_trusted_types=trusted_types(pipeline),
        )
        return run.info.run_id


def current_champion_score(cfg: TrainConfig) -> Optional[float]:
    """primary_metric of the registry version that holds the champion alias (None if there is none yet)."""
    client = mlflow.MlflowClient()
    metric = cfg.evaluation.primary_metric
    try:
        champion = client.get_model_version_by_alias(cfg.mlflow.registered_model_name, cfg.mlflow.champion_alias)
    except MlflowException:
        return None  # model or alias not created yet: the first winner becomes champion
    return client.get_run(champion.run_id).data.metrics.get(metric)


def register_best(runs: Dict[str, Dict], cfg: TrainConfig):
    """Register the run with the highest primary_metric, if it beats the champion.

    runs: {model_name: {"run_id": ..., "metrics": metrics.json dict}}
    Returns the new ModelVersion, or None when nothing was registered.
    """
    setup_mlflow(cfg)
    metric = cfg.evaluation.primary_metric
    best_name = max(runs, key=lambda name: runs[name]["metrics"][metric])
    best_score = runs[best_name]["metrics"][metric]

    ranking = sorted(runs, key=lambda name: runs[name]["metrics"][metric], reverse=True)
    print(f"\nRanking by {metric}: " + ", ".join(f"{n} {runs[n]['metrics'][metric]}" for n in ranking))

    champion_score = current_champion_score(cfg)
    if champion_score is not None and best_score <= champion_score:
        print(f"Best this time: {best_name} ({metric} {best_score}). "
              f"Champion still better or equal ({champion_score}), nothing registered.")
        return None

    client = mlflow.MlflowClient()
    client.set_tag(runs[best_name]["run_id"], "best_in_comparison", "true")
    version = mlflow.register_model(f"runs:/{runs[best_name]['run_id']}/model", cfg.mlflow.registered_model_name)
    client.set_registered_model_alias(cfg.mlflow.registered_model_name, cfg.mlflow.champion_alias, version.version)
    print(f"Registered {best_name} as {cfg.mlflow.registered_model_name} version {version.version} "
          f"(alias '{cfg.mlflow.champion_alias}', {metric} {best_score})")
    return version


def load_champion(cfg: Optional[TrainConfig] = None) -> Dict[str, Any]:
    """Load the champion from the MLflow registry, in the same shape as predict.load_bundle."""
    cfg = cfg or load_config()
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg.mlflow.tracking_uri))
    name, alias = cfg.mlflow.registered_model_name, cfg.mlflow.champion_alias

    client = mlflow.MlflowClient()
    try:
        version = client.get_model_version_by_alias(name, alias)
    except MlflowException as err:
        raise RuntimeError(
            f"Could not find '{name}@{alias}' in MLflow. Run python -m fraud_risk.run_experiment first."
        ) from err

    # Load by version number, so the model and its files always come from the same run.
    model_uri = f"models:/{name}/{version.version}"
    signature = mlflow.models.get_model_info(model_uri).signature
    files = f"runs:/{version.run_id}/run_folder"
    metrics = mlflow.artifacts.load_dict(f"{files}/metrics.json")

    return {
        "pipeline": mlflow.sklearn.load_model(model_uri),
        "feature_names": signature.inputs.input_names(),
        "config": yaml.safe_load(mlflow.artifacts.load_text(f"{files}/config.yaml")),
        "metrics": metrics,
        "recommended_threshold": metrics["recommended_threshold"],
        "run_dir": Path(client.get_run(version.run_id).data.tags["run_folder"]),
        "model_version": int(version.version),
    }