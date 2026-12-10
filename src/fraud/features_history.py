"""Исторические агрегаты по uid строго по прошлому

Для каждой строки i считаются агрегаты по строкам j той же группы (uid), где
TransactionDT_j < TransactionDT_i (строго). Транзакции в одну секунду (ties)
НЕ видят друг друга — это критично для отсутствия temporal leakage

Агрегаты:
- count_1h, count_24h, count_7d: число прошлых транзакций в окне
- amt_mean_past, amt_std_past: mean/std TransactionAmt по прошлым
- amt_ratio: TransactionAmt_i / amt_mean_past (во сколько раз текущая
  больше/меньше средней). NaN, если прошлых нет или mean=0
- time_since_prev: TransactionDT_i - max(TransactionDT_j) по прошлым, в секундах
  NaN для первой транзакции группы
- n_unique_<col>: число различных не-NaN значений col среди прошлых
  (по умолчанию DeviceInfo, P_emaildomain, addr2 — они НЕ входят в uid,
  поэтому имеют смысл; addr1 в uid -> бессмысленно)
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

DEFAULT_UNIQUE_COLS: tuple[str, ...] = ("DeviceInfo", "P_emaildomain", "addr2")
WINDOWS_SEC: dict[str, int] = {
    "1h": 3600,
    "24h": 86400,
    "7d": 7 * 86400,
}

def _group_history(
    ts: np.ndarray,
    amt: np.ndarray,
    unique_arrays: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Агрегаты для одной группы (уже отсортирована по ts, стабильно)

    Возвращает dict с массивами той же длины, что и ts
    """
    m = len(ts)
    out: dict[str, np.ndarray] = {
        f"count_{w}": np.zeros(m, dtype="int32") for w in WINDOWS_SEC
    }
    out["amt_mean_past"] = np.full(m, np.nan, dtype="float32")
    out["amt_std_past"] = np.full(m, np.nan, dtype="float32")
    out["amt_ratio"] = np.full(m, np.nan, dtype="float32")
    out["time_since_prev"] = np.full(m, np.nan, dtype="float32")
    for c in unique_arrays:
        out[f"n_unique_{c}"] = np.zeros(m, dtype="int16")

    amt_f64 = amt.astype("float64")
    cumsum1 = np.concatenate([[0.0], np.cumsum(amt_f64)])
    cumsum2 = np.concatenate([[0.0], np.cumsum(amt_f64 ** 2)])

    seen: dict[str, set] = {c: set() for c in unique_arrays}

    i = 0
    while i < m:
        j = i
        while j < m and ts[j] == ts[i]:
            j += 1

        past_end = i  
        n_past = past_end

        if n_past > 0:
            past_ts = ts[:past_end]
            dt_delta = ts[i] - past_ts
            for wname, wsec in WINDOWS_SEC.items():
                cnt = int((dt_delta < wsec).sum())
                out[f"count_{wname}"][i:j] = cnt

            s1 = cumsum1[past_end]
            s2 = cumsum2[past_end]
            mean = s1 / n_past
            var = max(s2 / n_past - mean * mean, 0.0)
            std = float(np.sqrt(var)) if n_past > 1 else np.nan

            out["amt_mean_past"][i:j] = mean
            out["amt_std_past"][i:j] = std
            if mean > 0:
                out["amt_ratio"][i:j] = (amt_f64[i:j] / mean).astype("float32")
            out["time_since_prev"][i:j] = float(ts[i] - ts[past_end - 1])

            for c in unique_arrays:
                out[f"n_unique_{c}"][i:j] = len(seen[c])

        for k in range(i, j):
            for c, arr in unique_arrays.items():
                v = arr[k]
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    seen[c].add(v)

        i = j

    return out


def add_uid_history_features(
    df: pd.DataFrame,
    group_col: str = "uid",
    time_col: str = "TransactionDT",
    amt_col: str = "TransactionAmt",
    unique_cols: Iterable[str] = DEFAULT_UNIQUE_COLS,
) -> pd.DataFrame:
    """Добавляет исторические агрегаты по group_col строго по прошлому

    Параметры
    ----------
    df : pd.DataFrame
        Должен содержать group_col, time_col, amt_col и колонки из unique_cols
    group_col : str
        Колонка группировки. По умолчанию 'uid' (из notebooks/13)
        Для «разных addr1» используйте group_col='uid_card' (card1..card6)
    time_col : str
        Время. По умолчанию TransactionDT (секунды)
    amt_col : str
        Сумма. По умолчанию TransactionAmt
    unique_cols : iterable of str
        Колонки для n_unique_<col> по прошлым. По умолчанию DeviceInfo,
        P_emaildomain, addr2 (не входят в uid, поэтому сигнал осмысленный)

    Возвращает
    ----------
    pd.DataFrame
        Копия df с новыми колонками. NaN/0 для первой строки каждой группы
    """
    for c in (group_col, time_col, amt_col, *unique_cols):
        if c not in df.columns:
            raise ValueError(f"missing column: {c}")

    out = df.copy()

    # Сортируем по (group, time, TransactionID) для стабильного порядка
    sort_cols = [group_col, time_col]
    if "TransactionID" in out.columns:
        sort_cols.append("TransactionID")
    work = out[sort_cols + [amt_col, *unique_cols]].copy()
    work = work.sort_values(sort_cols, kind="mergesort").reset_index()

    # Инициализируем колонки результата
    for w in WINDOWS_SEC:
        out[f"count_{w}"] = 0
    out["amt_mean_past"] = np.nan
    out["amt_std_past"] = np.nan
    out["amt_ratio"] = np.nan
    out["time_since_prev"] = np.nan
    for c in unique_cols:
        out[f"n_unique_{c}"] = 0

    # Прогон по группам
    for _, g in work.groupby(group_col, sort=False, observed=True):
        ts = g[time_col].to_numpy()
        amt = g[amt_col].to_numpy()
        uniq_arrays = {c: g[c].to_numpy() for c in unique_cols}
        res = _group_history(ts, amt, uniq_arrays)

        idx = g["index"].to_numpy()
        for k, v in res.items():
            out.loc[idx, k] = v

    # Приводим типы
    for w in WINDOWS_SEC:
        out[f"count_{w}"] = out[f"count_{w}"].astype("int32")
    out["amt_mean_past"] = out["amt_mean_past"].astype("float32")
    out["amt_std_past"] = out["amt_std_past"].astype("float32")
    out["amt_ratio"] = out["amt_ratio"].astype("float32")
    out["time_since_prev"] = out["time_since_prev"].astype("float32")
    for c in unique_cols:
        out[f"n_unique_{c}"] = out[f"n_unique_{c}"].astype("int16")

    return out