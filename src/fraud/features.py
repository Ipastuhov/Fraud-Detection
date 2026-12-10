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
    out["day_of_week"] = dt.dt.day_of_week.astype("int8")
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

# ---------- UID fingerprint (client identity approximation) ----------


UID_DEFAULT_COLS: tuple[str, ...] = (
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "day_first",
)


def add_day_first(
    df: pd.DataFrame,
    seconds_per_day: int = 86400,
) -> pd.DataFrame:
    """day_first_approx = floor(TransactionDT / seconds_per_day) - D1

    Идея из решений соревнования: если D1 — дни с момента первой активности
    карты (cumulative), то (день_транзакции - D1) даёт приблизительный день
    первой активности. Используется как часть fingerprint клиента

    ВАЖНО: если D1 оказался "дни с предыдущей транзакции" (non-cumulative),
    формула даёт день **предыдущей** транзакции, а не первой. Проверка
    семантики D1 на реальных данных — в notebooks/13_uid_fingerprint.ipynb

    Параметры
    ----------
    df : pd.DataFrame
        Должен содержать TransactionDT и D1
    seconds_per_day : int
        Для конверсии TransactionDT (секунды) в дни. По умолчанию 86400

    Возвращает
    ----------
    pd.DataFrame
        Копия df с колонкой day_first (float32; NaN где D1 is NaN)
    """
    for c in ("TransactionDT", "D1"):
        if c not in df.columns:
            raise ValueError(f"missing column: {c}")

    out = df.copy()
    txn_day = (out["TransactionDT"] // seconds_per_day).astype("int64")
    # float32 достаточно: диапазон ~0..200, NaN сохраняется
    out["day_first"] = (txn_day - out["D1"]).astype("float32")
    return out


def build_uid(
    df: pd.DataFrame,
    cols: tuple[str, ...] = UID_DEFAULT_COLS,
    uid_col: str = "uid",
) -> pd.DataFrame:
    """Собирает строковый fingerprint клиента из колонок cols

    Значения конкатенируются через '|', NaN -> 'NA'. Возвращает копию df
    с новой колонкой uid (string dtype)

    Параметры
    ----------
    df : pd.DataFrame
        Должен содержать все колонки из cols
    cols : tuple of str
        Колонки fingerprint. По умолчанию UID_DEFAULT_COLS
    uid_col : str
        Имя новой колонки. По умолчанию 'uid'

    Возвращает
    ----------
    pd.DataFrame
        Копия df с новой колонкой uid (string dtype)
    """
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns for uid: {missing}")

    out = df.copy()
    parts = [out[c].astype("string").fillna("NA") for c in cols]
    uid = parts[0]
    for p in parts[1:]:
        uid = uid.str.cat(p, sep="|")
    out[uid_col] = uid.astype("string")
    return out