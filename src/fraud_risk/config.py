"""Load configs/train_config.yaml into typed dataclasses.

Usage
-----
    from fraud_risk.config import load_config, set_global_seed

    cfg = load_config("configs/train_config.yaml")
    set_global_seed(cfg.project.random_state)

    cfg.split.test_size                      # 0.2
    cfg.models["random_forest"]              # {"n_estimators": 100, ...}
    cfg.model_params("random_forest")        # same dict, with random_state added
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "train_config.yaml"

# Models whose constructor does not accept random_state
_NO_SEED_MODELS: set = set()


@dataclass
class ProjectConfig:
    name: str
    random_state: int = 42


@dataclass
class PathsConfig:
    raw_data: Path
    processed_dir: Path
    scored_output: Path
    models_dir: Path
    visuals_dir: Path

    def resolve(self, root: Path) -> "PathsConfig":
        """Turn every relative path into an absolute one under the project root."""
        for name, value in vars(self).items():
            p = Path(value)
            setattr(self, name, p if p.is_absolute() else root / p)
        return self


@dataclass
class FeaturesConfig:
    target: str
    scale: List[str]
    passthrough: str = "remainder"
    drop: List[str] = field(default_factory=list)


@dataclass
class SplitConfig:
    test_size: float = 0.2
    stratify: bool = True

    def __post_init__(self):
        if not 0 < self.test_size < 1:
            raise ValueError(f"split.test_size must be between 0 and 1, got {self.test_size}")


@dataclass
class SamplerConfig:
    name: str = "smote"
    enabled: bool = True
    sampling_strategy: Union[str, float] = "auto"
    k_neighbors: int = 5


@dataclass
class EvaluationConfig:
    decision_threshold: float = 0.5
    primary_metric: str = "pr_auc"


@dataclass
class TierConfig:
    thresholds: List[int]
    labels: List[str]
    colors: List[str]

    def __post_init__(self):
        if not (len(self.thresholds) == len(self.labels) == len(self.colors)):
            raise ValueError("risk_scoring.tiers: thresholds, labels and colors must be the same length")
        if self.thresholds[0] != 0 or self.thresholds != sorted(self.thresholds):
            raise ValueError("risk_scoring.tiers.thresholds must start at 0 and be ascending")


@dataclass
class RiskScoringConfig:
    score_scale: int
    tiers: TierConfig

@dataclass
class ExplainabilityConfig:
    enabled: bool = True
    top_k: int = 3
    min_risk_score: int = 0
    global_sample_size: int = 2000

    def __post_init__(self):
        if self.top_k < 1:
            raise ValueError(f"explainability.top_k must be >= 1, got {self.top_k}")
        if self.global_sample_size < 1:
            raise ValueError("explainability.global_sample_size must be >= 1")

@dataclass
class MlflowConfig:
    enabled: bool = True
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "credit-card-fraud"
    compare_models: List[str] = field(default_factory=lambda: ["logistic", "random_forest", "xgboost"])
    register_best: bool = True
    registered_model_name: str = "fraud-risk-model"
    champion_alias: str = "champion"

@dataclass
class TrainConfig:
    project: ProjectConfig
    paths: PathsConfig
    features: FeaturesConfig
    split: SplitConfig
    sampler: SamplerConfig
    selected_model: str
    models: Dict[str, Dict[str, Any]]
    evaluation: EvaluationConfig
    risk_scoring: RiskScoringConfig
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)
    mlflow: MlflowConfig = field(default_factory=MlflowConfig)
    source_path: Optional[Path] = None

    def __post_init__(self):
        unknown = [m for m in self.mlflow.compare_models if m not in self.models]
        if unknown:
            raise ValueError(f"mlflow.compare_models has models not in models: {unknown}")
    
        if self.selected_model not in self.models:
            raise ValueError(
                f"selected_model '{self.selected_model}' not found in models: {list(self.models)}"
            )

    @property
    def seed(self) -> int:
        return self.project.random_state

    def model_params(self, name: str) -> Dict[str, Any]:
        """Hyperparameters for one model, with the global random_state injected."""
        params = dict(self.models[name])
        if name not in _NO_SEED_MODELS:
            params.setdefault("random_state", self.seed)
        return params

    def sampler_params(self) -> Dict[str, Any]:
        return {
            "sampling_strategy": self.sampler.sampling_strategy,
            "k_neighbors": self.sampler.k_neighbors,
            "random_state": self.seed,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Plain dict (paths as strings), handy for saving next to a model or logging to MLflow later."""
        from dataclasses import asdict

        def _clean(obj):
            if isinstance(obj, dict):
                return {k: _clean(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_clean(v) for v in obj]
            if isinstance(obj, Path):
                return str(obj)
            return obj

        d = _clean(asdict(self))
        d.pop("source_path", None)
        return d


def load_config(path: Union[str, Path, None] = None, root: Union[str, Path, None] = None) -> TrainConfig:
    """Read the YAML file and return a validated TrainConfig."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    root = Path(root) if root else PROJECT_ROOT
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    rs = raw["risk_scoring"]
    return TrainConfig(
        project=ProjectConfig(**raw["project"]),
        paths=PathsConfig(**{k: Path(v) for k, v in raw["paths"].items()}).resolve(root),
        features=FeaturesConfig(**raw["features"]),
        split=SplitConfig(**raw.get("split", {})),
        sampler=SamplerConfig(**raw.get("sampler", {})),
        selected_model=raw["selected_model"],
        models=raw["models"],
        evaluation=EvaluationConfig(**raw.get("evaluation", {})),
        risk_scoring=RiskScoringConfig(score_scale=rs["score_scale"], tiers=TierConfig(**rs["tiers"])),
        explainability=ExplainabilityConfig(**(raw.get("explainability") or {})),
        mlflow=MlflowConfig(**(raw.get("mlflow") or {})),
        source_path=path,
    )


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and hashing so every run is deterministic.

    Estimators and SMOTE still get random_state explicitly via
    cfg.model_params() / cfg.sampler_params(); this covers everything else.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


if __name__ == "__main__":
    cfg = load_config()
    set_global_seed(cfg.seed)
    print(f"Loaded {cfg.source_path}")
    print(f"  seed            : {cfg.seed}")
    print(f"  data            : {cfg.paths.raw_data}")
    print(f"  test_size       : {cfg.split.test_size}")
    print(f"  selected_model  : {cfg.selected_model}")
    print(f"  model params    : {cfg.model_params(cfg.selected_model)}")
    print(f"  sampler params  : {cfg.sampler_params()}")
