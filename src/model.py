"""
model.py
--------
XGBoost churn model + SHAP explainability.
"""

import numpy as np
import pandas as pd
import shap
import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, classification_report
import matplotlib.pyplot as plt


def train(X_train, y_train, X_test, y_test, params: dict = None) -> XGBClassifier:
    default_params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "use_label_encoder": False,
        "eval_metric": "auc",
        "random_state": 42,
    }
    if params:
        default_params.update(params)

    with mlflow.start_run():
        mlflow.log_params(default_params)

        model = XGBClassifier(**default_params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            early_stopping_rounds=20,
            verbose=False,
        )

        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        mlflow.log_metric("auc", auc)
        mlflow.xgboost.log_model(model, "model")
        print(f"AUC: {auc:.4f}")
        print(classification_report(y_test, model.predict(X_test)))

    return model


def explain(model: XGBClassifier, X_test: pd.DataFrame, save_path: str = "shap_summary.png"):
    """Generate SHAP summary plot - save as PNG for README."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP plot saved to {save_path}")
    return shap_values


def get_top_features(shap_values, feature_names, n: int = 5) -> list:
    """Return top-n features by mean absolute SHAP value."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:n]
    return [(feature_names[i], round(float(mean_abs[i]), 4)) for i in top_idx]
