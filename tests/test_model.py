"""
tests/test_model.py
-------------------
Basic sanity tests. Run with: pytest tests/
"""

import numpy as np
import pytest
from xgboost import XGBClassifier


def test_model_predicts_probabilities():
    """Model output should be probabilities between 0 and 1."""
    model = XGBClassifier(n_estimators=10, use_label_encoder=False, eval_metric="auc")
    X = np.random.rand(100, 5)
    y = np.random.randint(0, 2, 100)
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (100, 2)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_augmentation_size():
    """Augmented dataset should have exactly target_n rows."""
    import pandas as pd
    from src.data_prep import augment_to_500k

    df = pd.DataFrame({"a": range(100), "b": range(100), "Churn": [0, 1] * 50})
    aug = augment_to_500k(df, target_n=500_000)
    assert len(aug) == 500_000


def test_false_positive_reduction():
    """FP reduction should be positive when causal < naive."""
    from src.causal import false_positive_reduction
    reduction = false_positive_reduction(naive_effect=0.30, causal_effect=0.23)
    assert 0 < reduction < 1
