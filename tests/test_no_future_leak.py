import numpy as np
import pandas as pd
import pytest

from fraud.features import add_amount_features, add_time_features, add_day_first, build_uid, UID_DEFAULT_COLS
from fraud.features_history import add_uid_history_features


# Все признаки, которые должны остаться неизменными
FEATURE_COLS = [
    "log_amt", "amt_cents", "is_round", "is_99",
    "hour", "day_of_week", "is_weekend",
    "count_1h", "count_24h", "count_7d",
    "amt_mean_past", "amt_std_past", "amt_ratio",
    "time_since_prev",
    "n_unique_DeviceInfo", "n_unique_P_emaildomain", "n_unique_addr2",
]

def _apply_all_features(df: pd.DataFrame, base_date: str = "2017-11-30") -> pd.DataFrame:
    if "uid" not in df.columns:
        raise ValueError("uid column required")
    out = add_amount_features(df)
    out = add_time_features(out, base_date=base_date)
    out = add_uid_history_features(out, group_col="uid")
    return out


def _assert_unchanged(before: pd.DataFrame, after: pd.DataFrame, n_original: int) -> None:
    assert len(after) == n_original + 1, "sanity: after должен быть на 1 строку больше"
    for col in FEATURE_COLS:
        b = before[col].reset_index(drop=True)
        a = after.iloc[:n_original][col].reset_index(drop=True)
        pd.testing.assert_series_equal(
            b, a,
            check_names=False,
            check_dtype=False,   
            rtol=1e-6, atol=1e-6,
            obj=f"feature '{col}' changed after appending row (LEAK)",
        )


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "uid": ["A", "A", "A", "B", "B", "B", "B", "C", "C", "C"],
        "TransactionID": list(range(1, 11)),
        "TransactionDT": [0, 3600, 7200, 0, 1800, 3600, 90000, 0, 100, 200],
        "TransactionAmt": [100.0, 200.0, 300.0, 50.0, 75.0, 80.0, 90.0, 10.0, 20.0, 30.0],
        "DeviceInfo": ["iOS", "iOS", "Android", "iOS", "iOS", "Android", "iOS", "iOS", "iOS", "iOS"],
        "P_emaildomain": ["gmail"] * 10,
        "addr2": [1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 3.0, 5.0, 5.0, 5.0],
    })


def _make_new_row(template: pd.DataFrame, uid: str, tid: int, dt: int) -> pd.DataFrame:
    new = template.iloc[-1:].copy()
    new["uid"] = uid
    new["TransactionID"] = tid
    new["TransactionDT"] = dt
    return new


class TestSyntheticNoFuture:

    def test_new_uid_does_not_affect_previous(self, sample_df):
        before = _apply_all_features(sample_df)

        new_row = _make_new_row(sample_df, uid="Z_NEW", tid=999, dt=200_000)
        extended = pd.concat([sample_df, new_row], ignore_index=True)
        after = _apply_all_features(extended)

        _assert_unchanged(before, after, n_original=len(sample_df))

    def test_existing_uid_later_dt_does_not_affect(self, sample_df):

        before = _apply_all_features(sample_df)

        # uid A: max DT = 7200, ставлю 100_000
        new_row = _make_new_row(sample_df, uid="A", tid=999, dt=100_000)
        extended = pd.concat([sample_df, new_row], ignore_index=True)
        after = _apply_all_features(extended)

        _assert_unchanged(before, after, n_original=len(sample_df))

    def test_tie_with_max_dt_does_not_affect(self, sample_df):
        before = _apply_all_features(sample_df)

        new_row = _make_new_row(sample_df, uid="B", tid=999, dt=90_000)
        extended = pd.concat([sample_df, new_row], ignore_index=True)
        after = _apply_all_features(extended)

        _assert_unchanged(before, after, n_original=len(sample_df))

    def test_new_row_gets_features(self, sample_df):
        new_row = _make_new_row(sample_df, uid="B", tid=999, dt=100_000)
        extended = pd.concat([sample_df, new_row], ignore_index=True)
        after = _apply_all_features(extended)

        last = after.iloc[-1]
        assert last["count_24h"] >= 1
        assert not pd.isna(last["amt_mean_past"])
        assert last["time_since_prev"] >= 0


@pytest.mark.integration
class TestRealNoFuture:
    """На реальном train.parquet — интеграционная проверка"""

    def test_real_data_no_future_leak(self, real_train_df):
        df = real_train_df.head(5000).copy()
        df = add_day_first(df)
        df = build_uid(df, cols=UID_DEFAULT_COLS)

        before = _apply_all_features(df)

        new_row = df.iloc[-1:].copy()
        new_row["TransactionID"] = int(df["TransactionID"].max()) + 1
        new_row["TransactionDT"] = int(df["TransactionDT"].max()) + 1_000_000
        new_row["uid"] = "SYNTHETIC_UID"

        extended = pd.concat([df, new_row], ignore_index=True)
        after = _apply_all_features(extended)

        _assert_unchanged(before, after, n_original=len(df))