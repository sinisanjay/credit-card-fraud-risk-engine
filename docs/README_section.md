## Modular pipeline (Week 1)

The notebooks have been refactored into a Python package in `src/fraud_risk/`:

| File | Purpose |
|---|---|
| `configs/train_config.yaml` | All paths, features, split, seed and hyperparameters |
| `src/fraud_risk/config.py` | Loads and validates the YAML |
| `src/fraud_risk/preprocess.py` | Builds the (unfitted) preprocessor |
| `src/fraud_risk/train.py` | Stratified split, preprocessor + SMOTE + model pipeline, saves a run folder |
| `src/fraud_risk/evaluate.py` | Test metrics at 0.5 and a tuned threshold, writes `metrics.json` |
| `src/fraud_risk/predict.py` | `load_bundle()`, `predict_transactions()`, `predict_one()` |
| `tests/test_pipeline.py` | Smoke tests (synthetic data, ~15 s) |

```bash
pip install -r requirements.txt && pip install -e .
python -m fraud_risk.train
python -m fraud_risk.evaluate
pytest -q
```

Model configuration and test metrics: **[docs/model_card.md](docs/model_card.md)**. Current result: Random Forest + SMOTE, PR-AUC **0.875**, precision **0.853**, recall **0.827** at threshold 0.5.
