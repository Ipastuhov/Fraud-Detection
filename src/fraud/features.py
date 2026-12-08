"""Базовые признаки для fraud detection

Row-wise трансформации из текущей транзакции — не создают temporal leakage,
разрешены по docs/feature_policy.md:

- log_amt: монотонное преобразование TransactionAmt
- amt_cents, is_round, is_99: десятичная часть суммы (из текущей транзакции)
- hour, day_of_week, is_weekend: из TransactionDT (offset от base_date,
  допущение A1 — абсолютные значения условны)

Все функции:
- Не мутируют входной DataFrame (возвращают копию)
- Возвращают DataFrame (готово для .merge / .assign / сохранения)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

BASIC_FEATURE_COLUMNS: list[str] = [
    "log_amt",
    "amt_cents",
    "is_round",
    "is_99",
    "hour",
    "day_of_week",
    "is_weekend",
]


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет признаки из TransactionAmt

    - log_amt: log1p(TransactionAmt), float32. amt <= 0 -> log(1+0)=0 (defensive)
    - amt_cents: десятичная часть * 100, int8 [0..99]. NaN в amt -> -1
    - is_round: amt_cents == 0, int8
    - is_99: amt_cents == 99, int8

    Параметры
    ----------
    df : pd.DataFrame
        Должен содержать TransactionAmt

    Возвращает
    ----------
    pd.DataFrame
        Копия df с новыми колонками
    """
    if "TransactionAmt" not in df.columns:
        raise ValueError("missing column: TransactionAmt")

    out = df.copy()
    # float64 для точности cents: float32 на больших суммах теряет последние знаки
    amt_f64 = out["TransactionAmt"].astype("float64")

    # log1p: clip нижнюю границу, чтобы log1p(1+amt) не уходил в -inf
    amt_for_log = amt_f64.clip(lower=0.0)
    out["log_amt"] = np.log1p(amt_for_log).astype("float32")

    # cents: -1 для NaN (int8 не умеет хранить NaN)
    cents = ((amt_f64 * 100).round() % 100)
    cents = cents.where(amt_f64.notna(), -1).astype("int8")
    out["amt_cents"] = cents
    out["is_round"] = (cents == 0).astype("int8")
    out["is_99"] = (cents == 99).astype("int8")

    return out


def add_time_features(
    df: pd.DataFrame,
    base_date: str,
    dt_unit: str = "s",
) -> pd.DataFrame:
    """Добавляет признаки из TransactionDT

    - hour: час суток, int8 [0..23]. Условный (см. A1 в assumptions_and_risks.md)
    - day_of_week: 0=Mon..6=Sun, int8. Условный (A1)
    - is_weekend: day_of_week >= 5, int8

    Параметры
    ----------
    df : pd.DataFrame
        Должен содержать TransactionDT
    base_date : str
        Дата-якорь offset (из configs/config.yaml, time.base_date),
        например "2017-11-30"
    dt_unit : str
        Единица offset ("s" для секунд по умолчанию)

    Возвращает
    ----------
    pd.DataFrame
        Копия df с новыми колонками
    """
    if "TransactionDT" not in df.columns:
        raise ValueError("missing column: TransactionDT")

    out = df.copy()
    origin = pd.Timestamp(base_date)
    dt = pd.to_datetime(out["TransactionDT"], unit=dt_unit, origin=origin)

    out["hour"] = dt.dt.hour.astype("int8")
    out["day_of_week"] = dt.dt.dayofweek.astype("int8")
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")

    return out


def add_basic_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Добавляет все базовые row-wise признаки и возвращает DataFrame

    Оркестратор: add_amount_features + add_time_features

    Параметры
    ----------
    df : pd.DataFrame
        Должен содержать TransactionAmt и TransactionDT
    config : dict
        Результат yaml.safe_load(configs/config.yaml)
        Используется: config["time"]["base_date"], config["time"]["dt_unit"]

    Возвращает
    ----------
    pd.DataFrame
        Копия df с новыми колонками из BASIC_FEATURE_COLUMNS
    """
    if "time" not in config:
        raise ValueError("config missing 'time' section")
    time_cfg = config["time"]

    out = add_amount_features(df)
    out = add_time_features(
        out,
        base_date=time_cfg["base_date"],
        dt_unit=time_cfg.get("dt_unit", "s"),
    )
    return out