![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-green)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)


# Credit Card Fraud Risk Engine

End-to-end machine learning pipeline for fraud detection, explainable AI (SHAP), and business-oriented risk scoring.

> Portfolio project demonstrating fraud analytics, imbalanced classification,
> model evaluation, explainable AI and risk-based decision support.

## Table of Contents

- Business Problem
- Project Overview
- System Architecture
- Dataset
- Project Capabilities
- Model Comparison
- Final Model Selection
- Risk Scoring Engine
- Model Explainability
- Repository Structure
- Notebook Workflow
- Installation
- Visual Outputs
- Roadmap
- Author

## Business Problem

Credit card fraud is one of the most challenging problems faced by financial institutions. Fraudulent transactions account for only a tiny fraction of all transactions, creating an extremely imbalanced classification problem.

Traditional fraud detection systems often struggle to balance two competing objectives:

- Detect as many fraudulent transactions as possible.
- Minimize false positives that inconvenience genuine customers and increase investigation costs.

In addition to accurate detection, modern fraud detection systems are expected to provide transparent explanations for their decisions and translate technical model outputs into actionable business insights.

This project addresses these challenges by combining machine learning, configurable risk scoring, and explainable AI into a unified fraud risk engine.

## Project Overview

This project implements an end-to-end Credit Card Fraud Risk Engine that transforms raw transaction data into business-friendly fraud risk assessments.

The end-to-end workflow includes:

1. Data preprocessing and preparation.
2. Handling class imbalance using SMOTE within the training pipeline.
3. Training and comparing multiple machine learning models.
4. Selecting the best-performing model using fraud-relevant evaluation metrics.
5. Converting fraud probabilities into configurable business risk scores.
6. Assigning risk tiers and recommended actions.
7. Explaining model predictions using SHAP through a dedicated explainability module.

The project follows a modular design, with reusable Python components for preprocessing, model training, explainability, and risk scoring, making it suitable for extension into production environments.

## Key Features

- End-to-end fraud detection pipeline
- Handles severe class imbalance using SMOTE
- Compares multiple ML models
- Business-oriented risk scoring (0–1000)
- Configurable risk tiers and actions
- SHAP-based global and local explainability
- Modular, reusable Python architecture

## System Architecture

```mermaid
flowchart LR
    A[Credit Card Transactions] --> B[Data Validation]
    B --> C[Data Preprocessing]
    C --> D[Train-Test Split]
    D --> E[Training Pipeline]
    E --> F[Model Training and Comparison]
    F --> G[Selected Random Forest Model]

    G --> H[Fraud Probability]

    H --> I[Risk Scoring Engine]
    I --> J[Risk Score]
    J --> K[Risk Tier]
    K --> L[Recommended Action]

    H --> M[SHAP Explainability]
    M --> N[Global Explanations]
    M --> O[Local Transaction Explanations]
```

## Dataset

This project uses the **Credit Card Fraud Detection** dataset published by ULB and available on Kaggle.

**Dataset:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Due to the dataset's license and size, the raw data is **not included** in this repository.

After downloading:

1. Create the folder:

```text
data/raw/
```

2. Copy the downloaded file:

```text
creditcard.csv
```

into

```text
data/raw/
```

### Dataset summary

- **Transactions:** 284,807
- **Fraudulent transactions:** 492
- **Fraud rate:** approximately 0.172%
- **Target column:** `Class`
- **Legitimate transaction:** `Class = 0`
- **Fraudulent transaction:** `Class = 1`

### Features

- `Time` — elapsed time between each transaction and the first transaction
- `Amount` — transaction amount
- `V1`–`V28` — anonymized features produced through PCA transformation

###Target:

`Class`
  - 0 = Legitimate Transaction
  - 1 = Fraudulent Transaction


The severe class imbalance makes accuracy an unsuitable primary evaluation metric. The project therefore emphasizes PR-AUC, precision, recall, F1-score
and ROC-AUC.

---

## Project Capabilities

### Machine Learning Pipeline

- Reproducible preprocessing and model training pipeline
- Stratified train-test split
- Feature scaling where required
- SMOTE applied within the training pipeline
- Comparison of Logistic Regression, Random Forest and XGBoost

### Model Evaluation

- ROC-AUC
- PR-AUC
- Precision
- Recall
- F1-score
- Confusion matrix
- Precision-recall curve

### Risk Scoring

- Converts fraud probability into a configurable risk score
- Assigns risk tiers and recommended actions
- Supports batch transaction scoring
- Supports single-transaction scoring

### Explainable AI

- Global SHAP feature importance
- SHAP beeswarm and dependence analysis
- Local transaction-level explanations
- Feature contributions supporting reason-code generation

---

## Model Comparison

Three classification models were evaluated:

| Model | ROC-AUC | PR-AUC | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9699 | 0.7249 | 0.0580 | 0.9184 |
| XGBoost | 0.9766 | 0.7931 | 0.3664 | 0.8673 |
| **Random Forest** | 0.9683 | 0.8748 | 0.8526 | 0.8265 |


## Final Model Selection

Random Forest was selected as the final model because it achieved the strongest
PR-AUC and the best practical precision-recall balance among the evaluated
models.

Although Logistic Regression and XGBoost produced higher recall, they generated
substantially lower precision. Random Forest therefore provided a more useful
balance between detecting fraud and limiting unnecessary false alerts.

Its tree-based structure also supports efficient SHAP analysis for global and
transaction-level explanations.

---

## Risk Scoring Engine

The risk scoring engine converts the model's fraud probability into a
configurable score between **0 and 1000**.

Each transaction receives:

- Fraud probability;
- Risk score;
- Risk tier;
- Recommended action.

Example output:

```text
Fraud Probability : 0.8742
Risk Score         : 874 / 1000
Risk Tier          : High
Recommended Action : Escalate for investigation
```

---

## Model Explainability

SHAP is used to explain both overall model behaviour and individual transaction
predictions.

### Global explainability

Global SHAP analysis identifies:

- which features influence the model most;
- whether feature values increase or decrease predicted fraud risk;
- how feature effects vary across transactions.

### Local explainability

For an individual transaction, SHAP shows:

- the model's baseline prediction;
- features that increased fraud risk;
- features that reduced fraud risk;
- the final model prediction.

These feature-level contributions can support analyst-facing reason codes and
more transparent fraud-alert review.

---

## 📁 Repository Structure

```text
credit-card-fraud-risk-engine/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── scored/
│       └── scored_transactions.csv
│
├── models/
│   ├── best_model.pkl
│   ├── logistic.pkl
│   ├── random_forest.pkl
│   └── xgboost.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda_visualization.ipynb
│   ├── 03_model_training_and_evaluation.ipynb
│   ├── 04_explainability.ipynb
│   └── 05_risk_score_generation.ipynb
│
├── src/
│   ├── explainability_shap.py
│   ├── model_evaluate.py
│   ├── model_training.py
│   ├── pipeline_utils.py
│   ├── preprocessing.py
│   ├── risk_scorer.py
│   └── utils.py
│
├── visuals/
│   ├── confusion_matrix_random_forest.png
│   ├── model_comparison_metrics.png
│   ├── precision_recall_curve.png
│   ├── target_distribution.png
│   │
│   ├── explainability/
│   │   ├── shap_decision.png
│   │   ├── shap_force_static.png
│   │   ├── shap_force.html
│   │   ├── shap_fraud_batch_decision.png
│   │   ├── shap_global_importance.png
│   │   ├── shap_summary.png
│   │   └── waterfall.png
│   │
│   └── riskscore/
│       ├── risk_score_distribution.png
│       ├── risk_score_by_true_label.png
│       ├── risk_score_drift.png
│       └── risk_tier_breakdown.png
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Notebook Workflow

Run the notebooks sequentially because each notebook builds upon artifacts generated by the previous stage.

| Stage | Purpose |
|---|---|
| Data exploration | Analyse class imbalance, missing values and distributions |
| Model training | Build preprocessing and classification pipelines |
| Model evaluation | Compare models using fraud-relevant metrics |
| Explainability | Generate global and local SHAP explanations |
| Risk scoring | Convert fraud probabilities into risk scores and actions |


---

## Installation Instructions

### 1. Clone the repository

```bash
git clone https://github.com/<your-github-username>/credit-card-fraud-risk-engine.git
cd credit-card-fraud-risk-engine
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

#### Windows
.venv\Scripts\activate

#### macOS/Linux
source .venv/bin/activate

### 4. Install the dependencies.

```bash
pip install -r requirements.txt
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Execute the notebooks sequentially:

```text
01_data_understanding.ipynb
02_eda_visualization.ipynb
03_model_training_and_evaluation.ipynb
04_explainability.ipynb
05_risk_score_generation.ipynb
```

> **Note:** The notebooks were originally developed and tested in Google Colab. They are organized to run sequentially, with outputs from earlier notebooks being used by later stages of the workflow.

## Visual Outputs

The project generates visualizations to support model evaluation, risk analysis, and explainability, including:

- Target class distribution
- Model comparison metrics
- Precision–Recall curve
- Confusion matrix
- Risk score distribution
- Risk tier breakdown
- Global SHAP feature importance
- SHAP summary plot
- Local transaction explanations

### Model Comparison

![Model comparison](visuals/model_comparison_metrics.png)

### SHAP Feature Importance

![SHAP feature importance](visuals/explainability/shap_summary.png)

### Risk Score Distribution

![Risk Score Distribution](visuals/riskscore/risk_score_distribution.png)


## 🚀 Roadmap

The following enhancements are planned for future releases:

### Next Release

- Integrate SHAP outputs into the Risk Scoring Engine to enrich transaction-level risk assessments with feature contribution explanations.

> **Current status:** The SHAP explainability module has been implemented and validated independently. Integration of explainability outputs into the Risk Scoring Engine is planned as the next enhancement.

### Future Enhancements

- Tune decision thresholds using business costs for false positives and false negatives.
- Add probability calibration.
- Implement model and data drift monitoring.
- Develop a FastAPI-based inference service.
- Containerize the application using Docker.
- Add MLflow for experiment tracking and model versioning.
- Build an interactive dashboard for fraud monitoring and risk analysis.


## Author

**Dr. Sini Govindapillai**

LinkedIn:  https://www.linkedin.com/in/sini-govinda-pillai-phd-9239b466/

Data Science and AI professional with experience in banking systems,
risk-sensitive applications, machine learning and explainable AI.

Areas of interest:

- Fraud and risk analytics
- Explainable machine learning
- Banking and financial services
- Applied data science


## License

This project is released under the MIT License. See the LICENSE file for details.

## Acknowledgements

Dataset:
Credit Card Fraud Detection Dataset (ULB Machine Learning Group)