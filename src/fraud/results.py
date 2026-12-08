"""Накопительный файл результатов моделей: reports/results.csv

Одна строка = одна модель (уникальный ключ `model`). При повторном
добавлении той же модели строка **заменяется** (idempotent rerun)
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

RESULTS_PATH = Path("reports/results.csv")

# Порядок колонок в файле (для читаемости diff)
RESULTS_COLUMNS: list[str] = [
    "timestamp", "model", "features", "params",
    "alert_rate", "fp_cost",
    "pr_auc", "roc_auc", "precision", "recall", "money_recall",
    "n_alerts", "expected_cost", "savings", "savings_pct",
]

# Колонки, которые берутся из `evaluate_all()`
METRIC_COLUMNS: list[str] = [
    "pr_auc", "roc_auc", "precision", "recall", "money_recall",
    "n_alerts", "expected_cost", "savings", "savings_pct",
]


def append_results(
    model: str,
    features: str,
    params: str,
    metrics: dict[str, Any],
    alert_rate: float,
    fp_cost: float,
    path: Path = RESULTS_PATH,
    replace: bool = True,
) -> pd.DataFrame:
    """Добавить (или заменить) строку в results.csv

    Параметры
    ----------
    model : str
        Уникальное имя модели (`random`, `amount`, `LR`, ...)
    features : str
        Краткое описание фичей (`"none"`, `"39 numeric"`, `"434 all"`)
    params : str
        Гиперпараметры / описание (`"C=1.0, class_weight=balanced"`)
    metrics : dict
        Результат `evaluate_all()` на val
    alert_rate : float
        Контекст: доля алертов
    fp_cost : float
        Контекст: стоимость FP
    path : Path
        Куда писать. По умолчанию `reports/results.csv`
    replace : bool
        Если True и `model` уже есть в файле — заменить строку
        (idempotent rerun). Если False — всегда добавлять

    Возвращает
    ----------
    pd.DataFrame
        Актуальное содержимое файла (после добавления / замены)
    """
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model": model,
        "features": features,
        "params": params,
        "alert_rate": float(alert_rate),
        "fp_cost": float(fp_cost),
    }
    for k in METRIC_COLUMNS:
        row[k] = float(metrics[k]) if k in metrics else float("nan")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        df = pd.read_csv(path)
    else:
        df = pd.DataFrame(columns=RESULTS_COLUMNS)

    if replace and model in df["model"].values:
        df = df[df["model"] != model].copy()

    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    priority = {"random": 0, "amount": 1, "LR": 2}
    df["_order"] = df["model"].map(lambda m: priority.get(m, 99))
    df = df.sort_values(["_order", "model"]).drop(columns="_order").reset_index(drop=True)
    df = df[RESULTS_COLUMNS]

    df.to_csv(path, index=False)
    return df


def load_results(path: Path = RESULTS_PATH) -> pd.DataFrame:
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=RESULTS_COLUMNS)