"""
data_prep.py
------------
Load and preprocess the IBM Telco Churn dataset.
Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Place CSV at: data/telco_churn.csv
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


def load_and_encode(path: str = "data/telco_churn.csv") -> pd.DataFrame:
    df = pd.read_csv(path)

    # Fix TotalCharges (has whitespace blanks)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Encode target
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # Encode all object columns
    for col in df.select_dtypes("object").columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    return df


def augment_to_500k(df: pd.DataFrame, target_n: int = 500_000, random_state: int = 42) -> pd.DataFrame:
    """
    Augment small dataset to 500K rows via oversampling + Gaussian noise.
    Mirrors real-world scenario of large user bases.
    """
    np.random.seed(random_state)
    n_orig = len(df)
    repeats = target_n // n_orig + 1
    df_aug = pd.concat([df] * repeats, ignore_index=True).iloc[:target_n]

    numeric_cols = df_aug.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "Churn"]
    df_aug[numeric_cols] += np.random.normal(0, 0.02, df_aug[numeric_cols].shape)
    df_aug[numeric_cols] = df_aug[numeric_cols].clip(lower=0)

    return df_aug


def split(df: pd.DataFrame, target: str = "Churn", test_size: float = 0.2, random_state: int = 42):
    X = df.drop(columns=[target, "customerID"], errors="ignore")
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
