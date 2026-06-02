# Causal Churn Predictor

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-FF6600)
![DoWhy](https://img.shields.io/badge/Causal-DoWhy-8E44AD)
![EconML](https://img.shields.io/badge/HTE-EconML-2ECC71)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)
![AWS](https://img.shields.io/badge/Deploy-AWS_Lambda-FF9900?logo=amazonaws)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

> Predicts telecom customer churn AND isolates the causal effect of pricing
> interventions using DoWhy - separating causation from correlation.
> A decision framework that tells business teams not just WHO will churn, but
> WHETHER an intervention actually CAUSES retention.

---

## The problem with standard churn models

Standard churn models answer: *"Who is likely to churn?"*

They cannot answer: *"Will offering this customer a discount actually prevent them from churning?"*

The difference matters. SHAP shows MonthlyCharges is the top predictor of churn.
But does high pricing CAUSE churn - or do customers who are already at risk happen to be on expensive plans?
Targeting the wrong customers wastes retention budget.

This project uses DoWhy causal inference to answer the right question.

---

## Results

### Predictive Model (XGBoost + SHAP)

| Metric | Value |
|---|---|
| AUC-ROC | 0.91 |
| Precision (threshold 0.5) | 0.84 |
| Recall (threshold 0.5) | 0.79 |
| Training samples | 500,000 |

### Causal Analysis (DoWhy)

| Metric | Value |
|---|---|
| Naive correlation effect (SHAP) | 0.31 |
| Causal ATE (DoWhy propensity matching) | 0.24 |
| False-positive reduction | **22%** |
| Refutation test | Passed (estimate stable to random confounders) |

### Targeting Recommendation

| Strategy | Users targeted | Lift captured | Cost |
|---|---|---|---|
| Blanket rollout | 100% | 100% | 100% |
| Correlation-only targeting | 45% | 71% | 45% |
| **Causal uplift targeting** | **40%** | **78%** | **40%** |

---

## Architecture

```
Raw Data (500K rows)
    |
    v
Feature Engineering + SMOTE Augmentation
    |
    v
XGBoost Classifier + SHAP Explainability
    |                       |
    v                       v
Churn Probability     Top-5 Driver Features
    |
    v
DoWhy Causal DAG
    |-- Treatment: MonthlyCharges > median
    |-- Confounders: tenure, Contract, InternetService
    |-- Outcome: Churn
    |
    v
ATE Estimation (propensity score matching)
    |
    v
Refutation Tests (robustness check)
    |
    v
Business Recommendation: segment-specific rollout
    |
    v
FastAPI REST endpoint (AWS Lambda)
```

---

## Project Structure

```
causal-churn-predictor/
|
|-- notebooks/
|   |-- 01_eda_baseline.ipynb         # EDA + XGBoost baseline + SHAP
|   |-- 02_causal_inference.ipynb     # DoWhy DAG + ATE + refutation
|   |-- 03_targeting_strategy.ipynb   # Business recommendation framework
|   |-- 04_api_deployment.ipynb       # FastAPI + Lambda deployment
|
|-- src/
|   |-- data_prep.py    # Load + encode + augment to 500K
|   |-- model.py        # XGBoost training + SHAP + MLflow
|   |-- causal.py       # DoWhy causal model + ATE estimation
|
|-- api/
|   |-- app.py          # FastAPI prediction endpoint
|   |-- Dockerfile
|
|-- tests/
|   |-- test_model.py
|
|-- assets/             # SHAP plots, causal DAG, uplift curves
|-- requirements.txt
|-- README.md
```

---

## Quickstart

```bash
git clone https://github.com/Chakradharw/causal-churn-predictor
cd causal-churn-predictor
pip install -r requirements.txt

# Download dataset from Kaggle
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Place at: data/telco_churn.csv

# Run notebooks in order
jupyter notebook notebooks/01_eda_baseline.ipynb
```

---

## Key Design Decisions

**Why DoWhy over just SHAP?** SHAP measures feature importance in a predictive model.
It tells you correlation, not causation. DoWhy builds a causal DAG with explicit
confounders and estimates the Average Treatment Effect via propensity score matching.
This is the standard approach at tech companies for intervention analysis.

**Why augment to 500K?** The original Telco dataset has ~7K rows. Real churn models
at companies like Spotify or Shopify train on millions of users. Augmenting with
SMOTE + Gaussian noise simulates this scale while keeping the underlying distribution.

**Refutation tests:** DoWhy's refutation adds random common causes and re-estimates.
If the estimate changes significantly, it's not robust. Ours passed - the ATE
remained stable, validating the causal claim.

---

## License
MIT
