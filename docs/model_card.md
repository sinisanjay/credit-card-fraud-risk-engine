# Model card: credit card fraud detector

| | |
|---|---|
| Model | Random Forest with SMOTE oversampling, in one scikit-learn / imbalanced-learn pipeline |
| Version | run `20261130-080150_random_forest` |
| Task | Binary classification: is a card transaction fraudulent (`Class = 1`)? |
| Owner | Sini G |
| Code | `src/fraud_risk/` (train.py, evaluate.py, predict.py) |
| Config | `configs/train_config.yaml` (single source of every setting below) |
| Metrics file | [`docs/metrics.json`](metrics.json) (copy of the run folder's `metrics.json`) |

## 1. Data

- **Source:** [Kaggle: Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), `data/raw/creditcard.csv` (150 MB, not committed to Git).
- **Rows:** 284,807 transactions by European cardholders over 2 days in September 2013.
- **Fraud rate:** 492 frauds, **0.17%**. That's heavily imbalanced, so accuracy is not used.
- **Missing values:** none.

## 2. Feature set (30 inputs)

| Feature | Description | Preprocessing |
|---|---|---|
| `Time` | Seconds since the first transaction in the dataset | Median imputer, then StandardScaler |
| `Amount` | Transaction amount (EUR) | Median imputer, then StandardScaler |
| `V1` to `V28` | Anonymised PCA components of the original card features | Passed through unchanged (already scaled) |

Target: `Class` (0 = legitimate, 1 = fraud). No engineered features yet.

The preprocessor is built in `preprocess.py` and fitted **only on the training split**, inside the pipeline, so no test-set statistics leak into training.

## 3. Pipeline and hyperparameters

```
ColumnTransformer (impute + scale Time, Amount; pass V1..V28)
  -> SMOTE (training only; skipped at prediction time)
  -> RandomForestClassifier
```

| Component | Parameter | Value |
|---|---|---|
| Global | `random_state` | 42 (split, SMOTE, CV folds and model) |
| SMOTE | `sampling_strategy` | `auto` (fraud oversampled to match legitimate count) |
| SMOTE | `k_neighbors` | 5 |
| RandomForest | `n_estimators` | 100 |
| RandomForest | `max_depth` | None (fully grown trees) |
| RandomForest | `n_jobs` | -1 |

The preprocessor and model are saved together as one file (`model_pipeline.joblib`), so they cannot drift out of sync.

## 4. Train/test split

- **Method:** stratified random split (`train_test_split`, `stratify=Class`, `random_state=42`).
- **Sizes:** train 227,845 rows (fraud rate 0.173%), test 56,962 rows (0.172%), **98 frauds in test**.
- **Reproducibility:** the test row ids are saved in each run's `split.json`. Same data and same seed give the same rows and identical predictions (checked by `tests/test_pipeline.py`).
- **Why not time-based:** `Time` covers only 48 hours, which is too short for a meaningful train-on-past and test-on-future split. A time-based split should replace this once real data spans months.

## 5. Decision threshold

- **Default:** 0.5.
- **Tuned:** **0.54**, chosen to maximise F1 using 3-fold cross-validated predictions on the **training rows only**. The test set was not used to pick it.
- **Recommendation:** keep **0.5**. The tuned threshold is almost identical (F1 0.838 vs 0.839).
- **High-recall option:** `python -m fraud_risk.evaluate --objective recall --min-recall 0.9` gives a threshold of about 0.07. That catches about 91% of fraud but raises about 420 false alarms per 57k transactions. This is a business choice between missed fraud and customer friction.

## 6. Held-out test metrics

| Metric | Threshold 0.5 | Tuned 0.54 |
|---|---|---|
| **PR-AUC (average precision)** | **0.8749** | same (threshold-free) |
| ROC-AUC | 0.9683 | same |
| Precision | 0.8526 | 0.8602 |
| Recall | 0.8265 | 0.8163 |
| F1 | 0.8394 | 0.8377 |
| True positives (fraud caught) | 81 | 80 |
| False positives (false alarms) | 14 | 13 |
| False negatives (fraud missed) | 17 | 18 |
| True negatives | 56,850 | 56,851 |

### Model comparison (same split, same seed, notebook 03)

| Model | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression + SMOTE | 0.725 | 0.970 | 0.058 | 0.918 |
| **Random Forest + SMOTE** | **0.875** | 0.968 | **0.853** | 0.827 |
| XGBoost + SMOTE | 0.793 | 0.977 | 0.366 | 0.867 |

Random Forest was selected for the best PR-AUC and the best precision/recall balance at 0.5.

## 7. Environment

Developed on Python 3.14 (Windows); verified on Python 3.13 (Linux) with scikit-learn 1.9.1, imbalanced-learn 0.14.2, xgboost 2.1.4, pandas 3.1.1, numpy 2.5.5. Exact versions are in `requirements-lock.txt`.

## 8. How to reproduce

```bash
pip install -r requirements.txt && pip install -e .
python -m fraud_risk.train        # -> artifacts/<timestamp>_random_forest/
python -m fraud_risk.evaluate     # -> metrics.json + pr_curve.png in that folder
pytest -q                         # smoke tests, ~15 s, no dataset needed
```

## 9. Limitations

- **Probabilities are not calibrated.** SMOTE inflates `fraud_probability`, so use it as a ranking score with a threshold, not as a true fraud rate.
- **Small fraud sample:** only 98 test frauds, so one more or fewer caught moves recall by about 1 point. Report confidence intervals before production.
- **Old, anonymised data** from 2013: V1 to V28 can't be explained in business terms, and patterns may have drifted.
- **No monitoring yet.** Drift checks and MLflow tracking are planned for the next weeks.
