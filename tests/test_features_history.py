"""Тесты для fraud.features_history

Readiness: все агрегаты считаются только по строкам с меньшим TransactionDT
"""
import numpy as np
import pandas as pd
import pytest

from fraud.features_history import add_uid_history_features


@pytest.fixture
def simple_df():
    """Один uid, 4 транзакции, известные ответы

    ts: 0, 3600, 7200, 90000
    amt: 100, 200, 300, 50
    """
    return pd.DataFrame({
        "uid": ["A"] * 4,
        "TransactionID": [1, 2, 3, 4],
        "TransactionDT": [0, 3600, 7200, 90000],
        "TransactionAmt": [100.0, 200.0, 300.0, 50.0],
        "DeviceInfo": ["iOS", "iOS", "Android", "iOS"],
        "P_emaildomain": ["gmail", "gmail", "yahoo", "gmail"],
        "addr2": [10.0, 10.0, 20.0, 10.0],
    })


class TestHistoryStrict:
    def test_first_row_is_empty(self, simple_df):
        """Первая строка uid: count=0, mean=NaN, time_since_prev=NaN."""
        out = add_uid_history_features(simple_df)
        first = out.loc[out["TransactionID"] == 1].iloc[0]
        for w in ("count_1h", "count_24h", "count_7d"):
            assert first[w] == 0, f"{w} should be 0, got {first[w]}"
        assert np.isnan(first["amt_mean_past"])
        assert np.isnan(first["time_since_prev"])
        assert np.isnan(first["amt_ratio"])

    def test_second_row_sees_first(self, simple_df):
        """Вторая: прошлое = только первая (amt=100)"""
        out = add_uid_history_features(simple_df)
        row2 = out.loc[out["TransactionID"] == 2].iloc[0]
        assert row2["count_1h"] == 1          # 0..3600 -> 1
        assert row2["count_24h"] == 1
        assert row2["amt_mean_past"] == pytest.approx(100.0)
        assert row2["time_since_prev"] == pytest.approx(3600.0)
        assert row2["amt_ratio"] == pytest.approx(200.0 / 100.0)

    def test_third_row_sees_both(self, simple_df):
        """Третья: прошлое = amt 100, 200 -> mean=150, count_1h=2 (0..7200, все <3600 от 7200)"""
        out = add_uid_history_features(simple_df)
        row3 = out.loc[out["TransactionID"] == 3].iloc[0]
        assert row3["count_1h"] == 2          # 0,3600 оба в [7200-3600, 7200)
        assert row3["amt_mean_past"] == pytest.approx(150.0)
        assert row3["n_unique_DeviceInfo"] == 1  # только iOS у прошлых
        assert row3["n_unique_P_emaildomain"] == 1  # только gmail

    def test_no_future_leak(self, simple_df):
        """Для 2-й строки mean_past НЕ включает amt=300 (будущее) и 50."""
        out = add_uid_history_features(simple_df)
        row2 = out.loc[out["TransactionID"] == 2].iloc[0]
        assert row2["amt_mean_past"] == pytest.approx(100.0)
        # Если бы видел будущее, mean был бы (100+200+300+50)/4=162.5 или (100+300)/2=200
        assert not np.isclose(row2["amt_mean_past"], 200.0)


class TestTies:
    def test_ties_do_not_see_each_other(self):
        """Три строки в одну секунду: все count=0, mean=NaN"""
        df = pd.DataFrame({
            "uid": ["A"] * 3,
            "TransactionID": [1, 2, 3],
            "TransactionDT": [1000, 1000, 1000],
            "TransactionAmt": [10.0, 20.0, 30.0],
            "DeviceInfo": ["iOS", "iOS", "iOS"],
            "P_emaildomain": ["gmail"] * 3,
            "addr2": [1.0, 1.0, 1.0],
        })
        out = add_uid_history_features(df)
        for tid in (1, 2, 3):
            row = out.loc[out["TransactionID"] == tid].iloc[0]
            assert row["count_24h"] == 0, f"tie row {tid} must not see other ties"
            assert np.isnan(row["amt_mean_past"])

    def test_after_ties_see_all(self):
        """Строка после ties видит все 3 (но не сама tie)"""
        df = pd.DataFrame({
            "uid": ["A"] * 4,
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [1000, 1000, 1000, 2000],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0],
            "DeviceInfo": ["iOS"] * 4,
            "P_emaildomain": ["gmail"] * 4,
            "addr2": [1.0] * 4,
        })
        out = add_uid_history_features(df)
        row4 = out.loc[out["TransactionID"] == 4].iloc[0]
        assert row4["count_24h"] == 3
        assert row4["amt_mean_past"] == pytest.approx((10 + 20 + 30) / 3)


class TestGroups:
    def test_groups_independent(self):
        """uid=A и uid=B не пересекаются."""
        df = pd.DataFrame({
            "uid": ["A", "A", "B", "B"],
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [0, 100, 0, 100],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0],
            "DeviceInfo": ["iOS"] * 4,
            "P_emaildomain": ["gmail"] * 4,
            "addr2": [1.0] * 4,
        })
        out = add_uid_history_features(df)
        assert out.loc[out["TransactionID"] == 2, "amt_mean_past"].iloc[0] == pytest.approx(10.0)
        assert out.loc[out["TransactionID"] == 4, "amt_mean_past"].iloc[0] == pytest.approx(30.0)


class TestContract:
    def test_returns_dataframe(self, simple_df):
        out = add_uid_history_features(simple_df)
        assert isinstance(out, pd.DataFrame)

    def test_no_mutation(self, simple_df):
        original = simple_df.copy()
        _ = add_uid_history_features(simple_df)
        pd.testing.assert_frame_equal(simple_df, original)

    def test_missing_column(self, simple_df):
        with pytest.raises(ValueError, match="uid"):
            add_uid_history_features(simple_df.drop(columns=["uid"]))