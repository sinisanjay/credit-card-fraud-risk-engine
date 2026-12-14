"""Shared test data and fixtures (pytest loads this file automatically).

Moved here from test_pipeline.py in Step 8 so test_explainability.py can reuse them.
"""

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_risk.config import PROJECT_ROOT, load_config
from fraud_risk.train import load_data, save_run, split_data, train_model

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
