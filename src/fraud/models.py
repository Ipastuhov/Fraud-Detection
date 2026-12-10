from __future__ import annotations
from typing import Sequence
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier


SIMPLE_NUMERIC_FEATURES: list[str] = (
    ["TransactionAmt", "TransactionDT", "addr1", "addr2", "dist1", "dist2"]
    + ["card1", "card2", "card3", "card5"]
    + [f"C{i}" for i in range(1, 15)]       
    + [f"D{i}" for i in range(1, 16)]        
)

def build_simple_lr_pipeline(
    C: float = 1.0,
    class_weight: str | dict | None = "balanced",
    max_iter: int = 1000,
    random_state: int = 42,
) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=C,
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=random_state,
            solver="lbfgs",
        )),
    ])


def get_predictions(
    pipeline: Pipeline,
    df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> np.ndarray:
    X = df[list(feature_cols)].copy()
    for c in feature_cols:
        if X[c].dtype.name in ("category", "object", "string"):
            X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.astype("float64")
    return pipeline.predict_proba(X)[:, 1]


def build_lgbm_classifier(
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    min_child_samples: int = 20,
    scale_pos_weight: float | None = None,
    random_state: int = 42,
    **kwargs,
) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
        **kwargs,
    )