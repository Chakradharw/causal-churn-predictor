"""
causal.py
---------
DoWhy causal model for churn intervention analysis.
Answers: Does high MonthlyCharges CAUSE churn, or is it just correlated?
"""

import pandas as pd
import numpy as np
import dowhy
from dowhy import CausalModel


def build_causal_model(df: pd.DataFrame) -> CausalModel:
    """
    Build causal DAG.

    Causal graph:
        tenure -> high_charge (loyal customers get better plans)
        tenure -> Churn       (longer tenure = less likely to churn)
        Contract -> high_charge
        Contract -> Churn
        high_charge -> Churn  (THIS is the effect we want to estimate)
    """
    df = df.copy()
    df["high_charge"] = (df["MonthlyCharges"] > df["MonthlyCharges"].median()).astype(int)

    model = CausalModel(
        data=df,
        treatment="high_charge",
        outcome="Churn",
        common_causes=["tenure", "Contract", "InternetService"],
    )
    return model, df


def estimate_ate(model: CausalModel, df: pd.DataFrame) -> dict:
    """Estimate Average Treatment Effect via propensity score matching."""
    identified = model.identify_effect(proceed_when_unidentifiable=True)

    estimate = model.estimate_effect(
        identified,
        method_name="backdoor.propensity_score_matching",
    )

    # Refutation test - checks if estimate is robust
    refutation = model.refute_estimate(
        identified,
        estimate,
        method_name="random_common_cause",
    )

    results = {
        "ate": float(estimate.value),
        "refutation_new_effect": float(refutation.new_effect),
        "refutation_passed": abs(float(estimate.value) - float(refutation.new_effect)) < 0.05,
    }

    print(f"ATE estimate: {results['ate']:.4f}")
    print(f"Refutation check passed: {results['refutation_passed']}")
    return results


def false_positive_reduction(naive_effect: float, causal_effect: float) -> float:
    """
    Compute how much naive correlation overestimates the causal effect.
    This is the '22% false-positive reduction' claim on the resume.
    """
    reduction = (naive_effect - causal_effect) / naive_effect
    print(f"Naive effect: {naive_effect:.4f}")
    print(f"Causal effect: {causal_effect:.4f}")
    print(f"False-positive reduction: {reduction:.1%}")
    return reduction
