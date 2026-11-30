"""Step 4 - Reproducible split + training.

Replaces split_data() from src/preprocessing.py, the create_*_pipeline()
functions from src/model_training.py, and the training loop in notebook 03.

What it does:
    1. load creditcard.csv and check it
    2. stratified train/test split, seeded from the config
    3. build ONE pipeline: preprocessor -> SMOTE -> model (all unfitted)
    4. fit it on X_train, y_train only
    5. save a versioned run folder:
           artifacts/<YYYYMMDD-HHMMSS>_<model>/
               model_pipeline.joblib   preprocessor + model, fitted together
               config.yaml             exact config used for this run
               split.json              row counts, fraud rates, test-row ids
    evaluate.py (next step) adds metrics.json to the same folder.

Run from the repo root:
    python -m fraud_risk.train
    python -m fraud_risk.train --model xgboost
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import yaml
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline  # imblearn's Pipeline, because sklearn's can't hold SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .config import PROJECT_ROOT, TrainConfig, load_config, set_global_seed
from .preprocess import build_preprocessor

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_FILE = "model_pipeline.joblib"


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------

def load_data(cfg: TrainConfig) -> pd.DataFrame:
    path = Path(cfg.paths.raw_data)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}\n"
            "Put creditcard.csv (Kaggle mlg-ulb/creditcardfraud) in data/raw/."
        )
    df = pd.read_csv(path)

    target = cfg.features.target
    missing = [c for c in [target, *cfg.features.scale] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not set(df[target].unique()) <= {0, 1}:
        raise ValueError(f"'{target}' must contain only 0 and 1")
    return df


# ---------------------------------------------------------------------------
# 2. Reproducible split
# ---------------------------------------------------------------------------

@dataclass
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

    def summary(self) -> dict:
        return {
            "n_train": int(len(self.X_train)),
            "n_test": int(len(self.X_test)),
            "fraud_rate_train": round(float(self.y_train.mean()), 6),
            "fraud_rate_test": round(float(self.y_test.mean()), 6),
            "n_features": int(self.X_train.shape[1]),
        }


def split_data(df: pd.DataFrame, cfg: TrainConfig) -> DataSplit:
    """Stratified split: keeps the ~0.17% fraud rate equal in train and test.
    Same seed + same data = exactly the same rows every run."""
    X = df.drop(columns=[cfg.features.target, *cfg.features.drop])
    y = df[cfg.features.target]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.split.test_size,
        stratify=y if cfg.split.stratify else None,
        random_state=cfg.seed,
    )
    return DataSplit(X_train, X_test, y_train, y_test)


# ---------------------------------------------------------------------------
# 3. One end-to-end pipeline
# ---------------------------------------------------------------------------

def build_estimator(name: str, cfg: TrainConfig):
    params = cfg.model_params(name)  # hyperparameters + random_state from the YAML
    if name == "logistic":
        return LogisticRegression(**params)
    if name == "random_forest":
        return RandomForestClassifier(**params)
    if name == "xgboost":
        from xgboost import XGBClassifier  # only imported when needed

        return XGBClassifier(**params)
    raise ValueError(f"Unknown model '{name}'. Use logistic, random_forest or xgboost.")


def build_pipeline(name: str, cfg: TrainConfig) -> Pipeline:
    """preprocessor -> SMOTE -> model, all unfitted.

    SMOTE only runs during fit(), so synthetic fraud rows are created from
    training data only, and it is skipped automatically at predict time.
    """
    steps = [("preprocessor", build_preprocessor(cfg))]
    if cfg.sampler.enabled:
        steps.append(("smote", SMOTE(**cfg.sampler_params())))
    steps.append(("model", build_estimator(name, cfg)))
    return Pipeline(steps)


# ---------------------------------------------------------------------------
# 4. Train
# ---------------------------------------------------------------------------

def train_model(name: str, cfg: TrainConfig, split: DataSplit) -> Pipeline:
    pipeline = build_pipeline(name, cfg)
    pipeline.fit(split.X_train, split.y_train)  # the ONLY fit: train rows only
    return pipeline


# ---------------------------------------------------------------------------
# 5. Save a versioned run folder
# ---------------------------------------------------------------------------

def save_run(pipeline: Pipeline, cfg: TrainConfig, model_name: str, split: DataSplit,
             artifacts_dir: Path = ARTIFACTS_DIR) -> Path:
    run_dir = Path(artifacts_dir) / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{model_name}"
    run_dir.mkdir(parents=True, exist_ok=False)

    joblib.dump(pipeline, run_dir / MODEL_FILE, compress=3)

    resolved = cfg.to_dict()
    resolved["selected_model"] = model_name  # record what was actually trained
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    split_info = {
        **split.summary(),
        "feature_names": list(split.X_train.columns),
        "test_index": [int(i) for i in split.X_test.index],  # lets evaluate.py rebuild the exact test set
    }
    with open(run_dir / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f)

    return run_dir


def load_pipeline(run_dir) -> Pipeline:
    return joblib.load(Path(run_dir) / MODEL_FILE)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def run(config_path: Optional[str] = None, model_name: Optional[str] = None):
    cfg = load_config(config_path)
    set_global_seed(cfg.seed)
    model_name = model_name or cfg.selected_model

    df = load_data(cfg)
    split = split_data(df, cfg)
    print(f"Split: {split.summary()}")

    print(f"Training {model_name} ...")
    pipeline = train_model(model_name, cfg, split)

    run_dir = save_run(pipeline, cfg, model_name, split)
    print(f"Saved run folder: {run_dir}")
    return run_dir, pipeline, split


def main():
    parser = argparse.ArgumentParser(description="Train the fraud model and save a run folder.")
    parser.add_argument("--config", default=None, help="YAML config (default configs/train_config.yaml)")
    parser.add_argument("--model", default=None, help="Override selected_model: logistic | random_forest | xgboost")
    args = parser.parse_args()
    run(args.config, args.model)


if __name__ == "__main__":
    main()
