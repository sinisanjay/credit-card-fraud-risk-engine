# risk_scorer.py

"convert model probabilities into risk scores, tiers"

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib


@dataclass
class RiskTierConfig:
    """
    Defines the score bands used to label transactions.

    thresholds are inclusive lower bounds on a 0-1000 scale, e.g.
    [0, 300, 600, 850] means Low = 0-299, Medium = 300-599, etc.
    """
    thresholds: List[int] = field(default_factory=lambda: [0, 300, 600, 850])
    labels:     List[str] = field(default_factory=lambda: ["Low", "Medium", "High", "Critical"])
    colors:     List[str] = field(default_factory=lambda: ["#2ecc71", "#f39c12", "#e67e22", "#e74c3c"])

    def __post_init__(self):
        if len(self.thresholds) != len(self.labels):
            raise ValueError("thresholds and labels must have the same length.")
        if self.thresholds[0] != 0:
            raise ValueError("First threshold must be 0.")
        if self.thresholds != sorted(self.thresholds):
            raise ValueError("Thresholds must be in ascending order.")


class RiskScorer:
    """
    Wraps a trained fraud model and turns its probability output into an
    interpretable 0-1000 risk score, a tier label

    Works whether the saved model is a bare classifier (e.g. RandomForestClassifier)
    or a full sklearn/imblearn Pipeline (preprocessor + SMOTE + classifier) — the
    model itself always sees raw, untransformed features via predict_proba(),
    since a Pipeline transforms internally.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        visuals_dir: Union[str, Path] = "visuals",
        tier_config: Optional[RiskTierConfig] = None,
        score_scale: int = 1000,
    ):
        self.model_path = Path(model_path)
        self.visuals_dir = Path(visuals_dir)
        self.visuals_dir.mkdir(parents=True, exist_ok=True)
        self.tier_config = tier_config or RiskTierConfig()
        self.score_scale = score_scale

        self.model = None
        self.scored_df = None       # cache of the last score_batch() result

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_model(self) -> "RiskScorer":
        """Load the saved model from disk. Returns self so calls can be chained."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.model = joblib.load(self.model_path)
        print(f"Loaded model from {self.model_path} (type: {type(self.model).__name__})")
        return self

    # ------------------------------------------------------------------
    # Score / tier conversion
    # ------------------------------------------------------------------

    def _probability_to_score(self, probabilities: np.ndarray) -> np.ndarray:
        scores = np.round(probabilities * self.score_scale).astype(int)
        return np.clip(scores, 0, self.score_scale)

    def _assign_tier(self, score: int) -> str:
        tier_label = self.tier_config.labels[0]
        for threshold, label in zip(self.tier_config.thresholds, self.tier_config.labels):
            if score >= threshold:
                tier_label = label
        return tier_label

    def _assign_tiers_vectorised(self, scores: np.ndarray) -> np.ndarray:
        conditions = []
        thresholds = self.tier_config.thresholds
        for i, thresh in enumerate(thresholds):
            if i + 1 < len(thresholds):
                conditions.append((scores >= thresh) & (scores < thresholds[i + 1]))
            else:
                conditions.append(scores >= thresh)
        return np.select(conditions, self.tier_config.labels, default=self.tier_config.labels[0])



    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score_transaction(self, transaction: Union[pd.Series, pd.DataFrame, dict]) -> dict:
        """Score one transaction and return probability, score, tier"""
        if self.model is None:
            raise RuntimeError("Call load_model() first.")

        if isinstance(transaction, dict):
            transaction = pd.DataFrame([transaction])
        elif isinstance(transaction, pd.Series):
            transaction = transaction.to_frame().T

        prob = float(self.model.predict_proba(transaction)[0, 1])
        score = int(self._probability_to_score(np.array([prob]))[0])
        tier = self._assign_tier(score)

        action_map = {
            "Low": "Auto-approve transaction.",
            "Medium": "Trigger soft step-up authentication (SMS OTP).",
            "High": "Trigger hard step-up (call-centre verification).",
            "Critical": "Block transaction immediately and raise fraud alert.",
        }

        return {
            "fraud_probability": round(prob, 6),
            "risk_score": score,
            "risk_tier": tier,
            "tier_color": self.tier_config.colors[self.tier_config.labels.index(tier)],
            "recommended_action": action_map.get(tier, "Manual review required."),
        }

    def score_batch(self, X: pd.DataFrame, transaction_ids=None) -> pd.DataFrame:
        """Score every row in X. Stores and returns the result as self.scored_df."""
        if self.model is None:
            raise RuntimeError("Call load_model() first.")

        proba_fraud = self.model.predict_proba(X)[:, 1]
        scores = self._probability_to_score(proba_fraud)
        tiers = self._assign_tiers_vectorised(scores)

        action_map = {
            "Low": "Auto-approve transaction.",
            "Medium": "Trigger soft step-up authentication (SMS OTP).",
            "High": "Trigger hard step-up (call-centre verification).",
            "Critical": "Block transaction immediately and raise fraud alert.",
        }

        self.scored_df = pd.DataFrame({
            "transaction_id": transaction_ids if transaction_ids is not None else np.arange(len(X)),
            "fraud_probability": np.round(proba_fraud, 6),
            "risk_score": scores,
            "risk_tier": tiers,
            "recommended_action": [action_map[t] for t in tiers],
        })

        print(f"Scored {len(X):,} transactions. Tier counts: "
              f"{self.scored_df['risk_tier'].value_counts().to_dict()}")
        return self.scored_df

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def plot_score_distribution(self, scored_df=None, filename="risk_score_distribution.png", figsize=(11, 5)):
        df = scored_df if scored_df is not None else self.scored_df
        if df is None:
            raise RuntimeError("Run score_batch() first.")

        fig, ax = plt.subplots(figsize=figsize)
        ax.hist(df["risk_score"], bins=50, color="#2c3e50", edgecolor="white", alpha=0.85)

        for thresh, label, color in zip(self.tier_config.thresholds[1:],
                                         self.tier_config.labels[1:],
                                         self.tier_config.colors[1:]):
            ax.axvline(thresh, color=color, linestyle="--", linewidth=2, label=label)

        ax.set_xlabel("Risk score (0 = legit, 1000 = fraud)")
        ax.set_ylabel("Number of transactions")
        ax.set_title("Risk score distribution")
        ax.legend()
        fig.tight_layout()

        out_path = self.visuals_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {out_path}")
        return fig

    def plot_tier_breakdown(self, scored_df=None, filename="risk_tier_breakdown.png"):
        df = scored_df if scored_df is not None else self.scored_df
        if df is None:
            raise RuntimeError("Run score_batch() first.")

        counts = df["risk_tier"].value_counts().reindex(self.tier_config.labels, fill_value=0)

        fig, (ax_pie, ax_bar) = plt.subplots(1, 2, figsize=(12, 5))
        ax_pie.pie(counts, labels=counts.index, colors=self.tier_config.colors, autopct="%1.1f%%")
        ax_pie.set_title("Share of transactions by tier")

        ax_bar.bar(counts.index, counts.values, color=self.tier_config.colors)
        ax_bar.set_ylabel("Number of transactions")
        ax_bar.set_title("Count of transactions by tier")

        fig.tight_layout()
        out_path = self.visuals_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {out_path}")
        return fig

    def plot_score_by_true_label(self, scored_df, y_true, filename="risk_score_by_true_label.png"):
        plot_df = scored_df[["risk_score"]].copy()
        plot_df["label"] = np.where(pd.Series(y_true).values == 1, "Fraud", "Legitimate")

        fig, ax = plt.subplots(figsize=(9, 5))
        for label, color in [("Legitimate", "#2ecc71"), ("Fraud", "#e74c3c")]:
            subset = plot_df.loc[plot_df["label"] == label, "risk_score"]
            ax.hist(subset, bins=40, alpha=0.6, label=label, color=color)

        ax.set_xlabel("Risk score")
        ax.set_ylabel("Number of transactions")
        ax.set_title("Score distribution by true label")
        ax.legend()
        fig.tight_layout()

        out_path = self.visuals_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {out_path}")
        return fig

    def plot_score_drift(self, scored_df, time_col, filename="risk_score_drift.png", window_size="1H"):
        df = scored_df.copy()
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col).set_index(time_col)

        rolling_mean = df["risk_score"].resample(window_size).mean()

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(rolling_mean.index, rolling_mean.values, color="#3498db", linewidth=2)
        ax.axhline(rolling_mean.mean(), color="#e74c3c", linestyle="--", label="Overall mean")
        ax.set_ylabel("Rolling mean risk score")
        ax.set_xlabel("Time")
        ax.set_title(f"Risk score drift ({window_size} rolling window)")
        ax.legend()
        fig.tight_layout()

        out_path = self.visuals_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {out_path}")
        return fig

    # ------------------------------------------------------------------
    # Export / summary
    # ------------------------------------------------------------------

    def export_scored_results(self, output_path: Union[str, Path], scored_df=None) -> Path:
        df = scored_df if scored_df is not None else self.scored_df
        if df is None:
            raise RuntimeError("Run score_batch() first.")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"Exported {len(df):,} rows -> {out}")
        return out

    def score_summary(self, scored_df=None) -> pd.DataFrame:
        df = scored_df if scored_df is not None else self.scored_df
        if df is None:
            raise RuntimeError("Run score_batch() first.")

        summary = (
            df.groupby("risk_tier")["risk_score"]
            .agg(count="count", mean="mean", min="min", max="max")
            .reindex(self.tier_config.labels)
            .fillna(0)
        )
        summary["percentage"] = (summary["count"] / len(df) * 100).round(2)
        summary["mean"] = summary["mean"].round(1)
        return summary
