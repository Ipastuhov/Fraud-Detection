"""Модели и sklearn Pipelines для fraud detection

Baseline 2: логистическая регрессия на простых числовых признаках
Пайплайн: imputation (median) -> StandardScaler -> LogisticRegression
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SIMPLE_NUMERIC_FEATURES: list[str] = (
    ["TransactionAmt", "TransactionDT", "addr1", "addr2", "dist1", "dist2"]
    + ["card1", "card2", "card3", "card5"]   # card4 — string (visa/mastercard/...), card6 — string
    + [f"C{i}" for i in range(1, 15)]        # C1..C14
    + [f"D{i}" for i in range(1, 16)]        # D1..D15
)


def build_simple_lr_pipeline(
    C: float = 1.0,
    class_weight: str | dict | None = "balanced",
    max_iter: int = 1000,
    random_state: int = 42,
) -> Pipeline:
    """Пайплайн: median imputation -> StandardScaler -> LogisticRegression

    Параметры
    ----------
    C : float
        Обратная сила регуляризации (sklearn LogisticRegression).
        Меньше — сильнее регуляризация
    class_weight : str | dict | None
        "balanced" компенсирует дисбаланс классов (fraud_rate ~3.5%).
        Без него модель предсказывает почти всегда 0
    max_iter : int
        Максимум итераций солвера
    random_state : int
        Seed для воспроизводимости

    Возвращает
    ----------
    sklearn.pipeline.Pipeline
        Необученный Pipeline. Вызовите `.fit(X_train, y_train)`
    """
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
    """Возвращает P(fraud=1) для df. Удобная обёртка для evaluate_all

    Приводит признаки к float64 (на случай category/string dtype)
    и вызывает predict_proba. NaN остаются NaN — им займётся imputer
    внутри Pipeline (если он там есть).

    Параметры
    ----------
    pipeline : fitted sklearn Pipeline
    df : pandas DataFrame
    feature_cols : list of feature column names

    Возвращает
    ----------
    np.ndarray, shape (n,), вероятность фрода
    """
    X = df[list(feature_cols)].copy()
    for c in feature_cols:
        if X[c].dtype.name in ("category", "object", "string"):
            X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.astype("float64")
    return pipeline.predict_proba(X)[:, 1]