# Fraud Risk Analytics System

## Business Problem
Financial institutions lose millions due to fraudulent transactions. Detecting fraud is challenging because:
- Fraud cases are extremely rare (class imbalance)
- Fraud patterns continuously evolve
- False positives impact customer experience

This project aims to build an end-to-end fraud detection and risk scoring system that mimics real-world banking workflows.

---

## Project Overview
This project detects fraudulent credit card transactions using machine learning techniques.
The system performs data preprocessing, class balancing with SMOTE, model training, risk scoring, and explainability using SHAP.
The goal is to improve fraud detection accuracy while reducing false positives.

## System Architecture

Data Ingestion → Data Cleaning → Feature Engineering → Model → Risk Scoring → Explainability → Dashboard

---

## Dataset
- Source: ULB Credit Card Fraud Dataset (Kaggle)

Features:
- Time
- Amount
- V1–V28 anonymized PCA features

Target:
- Class
  - 0 = Genuine Transaction
  - 1 = Fraudulent Transaction

Challenge:
- Highly imbalanced dataset (fraud < 1%)

---

## Key Features

### 1. Data Preprocessing
- Handling class imbalance using SMOTE
- Feature scaling
- Train-test split

### 2. Fraud Detection Models
- Logistic Regression
- Random Forest
- XGBoost 

### 3. Evaluation Metrics
- Precision
- Recall (critical for fraud detection)
- F1-score
- ROC-AUC

### 4. Risk Scoring Engine
- Converts model probability into a risk score (0–100)
- Risk categories:
  - High Risk (>80)
  - Medium Risk (50–80)
  - Low Risk (<50)

### 5. Model Explainability
- SHAP used to explain predictions
- Feature importance analysis

### 6. Data Pipeline Simulation
- End-to-end flow from raw data to prediction

### 7. Dashboard
- Fraud trends over time
- High-risk transactions
- Model performance metrics

---

## ⚖️ Key Business Insight

In fraud detection:
- High recall ensures more fraud is caught
- But excessive recall increases false positives

Balancing this trade-off is critical in real banking systems.

---

## 📁 Project Structure
src/ → Core pipeline and models
notebooks/ → EDA and experimentation
reports/ → Business and analysis reports
dashboard/ → Power BI dashboard
api/ → Deployment (optional)


---

## Installation Instructions

```bash
pip install -r requirements.txt
python src/pipeline/pipeline.py

Future Improvements
Real-time streaming data integration
Advanced anomaly detection models
API deployment for live scoring
👤 Author

Data Science & AI professional with experience in banking and risk-sensitive systems.

## Models Used

- Logistic Regression
- Random Forest
- XGBoost

Final Model:
Random Forest was selected due to better recall and fraud detection performance.

## Evaluation Metrics

- Precision
- Recall
- F1 Score
- ROC-AUC

Key Focus:
Recall was prioritized to minimize missed fraud cases.

##Results

## Results

- Accuracy: 99.2%
- Recall: 91%
- ROC-AUC: 0.97

The model successfully identified high-risk transactions while maintaining low false positives.

## Explainable AI

SHAP values were used to interpret model predictions.
This helps analysts understand why a transaction was flagged as fraudulent.

## Risk Scoring

- High Risk → Score > 80
- Medium Risk → 50–80
- Low Risk → < 50

## Project Structure

project/
│
├── data/
├── notebooks/
├── src/
├── models/
├── dashboard/
├── README.md
└── requirements.txt

## Future Improvements

- Real-time fraud detection
- Deep learning models
- API deployment
- Cloud integration using AWS/Azure

## Author

Dr. Sini Govindapillai
PhD in Information Technology
Data Science & AI Professional