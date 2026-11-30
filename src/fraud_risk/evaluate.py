"""Step 5 - Evaluation, separate from training.

Loads a saved run folder (from train.py), rebuilds the exact test set from
split.json, and writes metrics.json into the same folder.

Metrics (fraud is ~0.17% of rows, so accuracy is meaningless and not reported):
    PR-AUC (average precision)  main metric for rare-event problems
    ROC-AUC
    precision, recall, F1, confusion matrix   at two thresholds:
        - default 0.5
        - tuned threshold

How the threshold is tuned (no peeking at the test set):
    out-of-fold predictions on the TRAINING rows (cross-validation), then pick
    the threshold that maximises F1, or the highest threshold that still reaches
    a target recall. Only after that is the test set scored once.
    --tune-on test is available as a quick option, but its tuned numbers are
    optimistic and are flagged as such in metrics.json.

Run from the repo root:
    python -m fraud_risk.evaluate                       # latest run in artifacts/
    python -m fraud_risk.evaluate --run artifacts/20261130-080150_random_forest
    python -m fraud_risk.evaluate --objective recall --min-recall 0.90
    python -m fraud_risk.evaluate --tune-on test        # fast, optimistic
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .config import PROJECT_ROOT, load_config, set_global_seed
from .train import ARTIFACTS_DIR, build_pipeline, load_pipeline

METRICS_FILE = "metrics.json"


# ---------------------------------------------------------------------------
# Locating and loading a run
# ---------------------------------------------------------------------------

def latest_run(artifacts_dir: Path = ARTIFACTS_DIR) -> Path:
    runs = sorted(p for p in Path(artifacts_dir).glob("*") if (p / "model_pipeline.joblib").exists())
    if not runs:
        raise FileNotFoundError(f"No run folders in {artifacts_dir}. Run: python -m fraud_risk.train")
    return runs[-1]  # folder names start with a timestamp, so the last one is the newest


def load_run(run_dir: Path):
    """Return (pipeline, cfg, split_info) for one run folder."""
    run_dir = Path(run_dir)
    pipeline = load_pipeline(run_dir)
    cfg = load_config(run_dir / "config.yaml", root=PROJECT_ROOT)  # same settings the model was trained with
    with open(run_dir / "split.json", encoding="utf-8") as f:
        split_info = json.load(f)
    return pipeline, cfg, split_info


def rebuild_split(cfg, split_info):
    """Exactly the same train/test rows as training, using the saved test row ids."""
    df = pd.read_csv(cfg.paths.raw_data)
    features = split_info["feature_names"]
    target = cfg.features.target
    test_mask = df.index.isin(split_info["test_index"])
    if test_mask.sum() != split_info["n_test"]:
        raise ValueError(
            "The data file does not match this run (test rows differ). "
            "Was creditcard.csv changed after training?"
        )
    train_df, test_df = df[~test_mask], df[test_mask]
    return train_df[features], train_df[target], test_df[features], test_df[target]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def threshold_metrics(y_true, y_prob, threshold: float) -> Dict:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "flagged_rate": round(float(y_pred.mean()), 6),  # share of transactions we would stop
    }


def ranking_metrics(y_true, y_prob) -> Dict:
    """Threshold-free metrics."""
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def tune_threshold(y_true, y_prob, objective: str = "f1", min_recall: float = 0.9) -> float:
    """Pick a decision threshold from (y_true, y_prob) that were NOT the test set.

    objective="f1"     -> threshold with the best F1
    objective="recall" -> highest threshold whose recall is still >= min_recall
                          (catch at least X% of fraud with as few false alarms as possible)
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    precision, recall = precision[:-1], recall[:-1]  # last point has no threshold
    if objective == "f1":
        f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
        return float(thresholds[int(np.argmax(f1))])
    if objective == "recall":
        ok = np.where(recall >= min_recall)[0]
        if len(ok) == 0:
            raise ValueError(f"No threshold reaches recall {min_recall}")
        return float(thresholds[ok[-1]])
    raise ValueError("objective must be 'f1' or 'recall'")


def out_of_fold_probabilities(cfg, model_name, X_train, y_train, folds: int) -> np.ndarray:
    """Fraud probabilities for every training row from a model that did not see that row."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg.seed)
    return cross_val_predict(
        build_pipeline(model_name, cfg), X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def evaluate_run(
    run_dir: Optional[Path] = None,
    objective: str = "f1",
    min_recall: float = 0.9,
    tune_on: str = "cv",
    cv_folds: int = 3,
    save_plot: bool = True,
) -> Dict:
    run_dir = Path(run_dir) if run_dir else latest_run()
    pipeline, cfg, split_info = load_run(run_dir)
    set_global_seed(cfg.seed)
    model_name = cfg.selected_model
    print(f"Evaluating {run_dir.name} ({model_name})")

    X_train, y_train, X_test, y_test = rebuild_split(cfg, split_info)
    test_prob = pipeline.predict_proba(X_test)[:, 1]  # predict only: nothing is refitted

    if tune_on == "cv":
        print(f"Tuning threshold with {cv_folds}-fold CV on the training rows (takes a few minutes) ...")
        oof = out_of_fold_probabilities(cfg, model_name, X_train, y_train, cv_folds)
        tuned = tune_threshold(y_train, oof, objective, min_recall)
    elif tune_on == "test":
        tuned = tune_threshold(y_test, test_prob, objective, min_recall)
    else:
        raise ValueError("tune_on must be 'cv' or 'test'")

    default_t = cfg.evaluation.decision_threshold
    metrics = {
        "run": run_dir.name,
        "model": model_name,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "n_test": int(len(y_test)),
        "n_test_fraud": int(y_test.sum()),
        **ranking_metrics(y_test, test_prob),
        "default_threshold": threshold_metrics(y_test, test_prob, default_t),
        "tuned_threshold": {
            **threshold_metrics(y_test, test_prob, tuned),
            "objective": objective if objective == "f1" else f"recall>={min_recall}",
            "tuned_on": "train_cv" if tune_on == "cv" else "test (optimistic)",
        },
        "recommended_threshold": round(tuned, 4),
    }

    with open(run_dir / METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if save_plot:
        _save_pr_curve(y_test, test_prob, metrics, run_dir / "pr_curve.png")

    _print_summary(metrics)
    print(f"Saved {run_dir / METRICS_FILE}")
    return metrics


def _print_summary(m: Dict) -> None:
    print(f"\nPR-AUC {m['pr_auc']}   ROC-AUC {m['roc_auc']}   test fraud cases {m['n_test_fraud']}")
    rows = []
    for name in ["default_threshold", "tuned_threshold"]:
        t = m[name]
        cm = t["confusion_matrix"]
        rows.append([name, t["threshold"], t["precision"], t["recall"], t["f1"], cm["tp"], cm["fp"], cm["fn"]])
    print(pd.DataFrame(rows, columns=["", "threshold", "precision", "recall", "f1", "TP", "FP", "FN"])
          .to_string(index=False))


def _save_pr_curve(y_true, y_prob, m: Dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, label=f"{m['model']} (PR-AUC {m['pr_auc']})")
    for key, marker in [("default_threshold", "o"), ("tuned_threshold", "s")]:
        t = m[key]
        ax.scatter(t["recall"], t["precision"], marker=marker, s=60, zorder=3,
                   label=f"{key.replace('_', ' ')} = {t['threshold']}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve (test set)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Evaluate a saved run and write metrics.json")
    p.add_argument("--run", default=None, help="Run folder (default: newest in artifacts/)")
    p.add_argument("--objective", choices=["f1", "recall"], default="f1")
    p.add_argument("--min-recall", type=float, default=0.9)
    p.add_argument("--tune-on", choices=["cv", "test"], default="cv")
    p.add_argument("--cv-folds", type=int, default=3)
    p.add_argument("--no-plot", action="store_true")
    a = p.parse_args()
    evaluate_run(a.run, a.objective, a.min_recall, a.tune_on, a.cv_folds, not a.no_plot)


if __name__ == "__main__":
    main()
