"""Тесты для fraud.features

Проверяют корректность базовых признаков на маленьких синтетических
примерах с известным ответом. Плюс — контракт: не мутировать вход,
возвращать DataFrame
"""
import numpy as np
import pandas as pd
import pytest

from fraud.features import (
    BASIC_FEATURE_COLUMNS,
    add_amount_features,
    add_basic_features,
    add_time_features,
)


@pytest.fixture
def small_df():
    """5 строк с известными значениями, включая NaN в TransactionAmt"""
    return pd.DataFrame({
        "TransactionAmt": [10.0, 100.5, 99.99, 0.25, np.nan],
        "TransactionDT": [0, 3600, 86400, 3 * 86400, 4 * 86400],
    })


@pytest.fixture
def config():
    return {"time": {"base_date": "2017-11-30", "dt_unit": "s"}}


class TestAmountFeatures:
    def test_returns_dataframe(self, small_df):
        out = add_amount_features(small_df)
        assert isinstance(out, pd.DataFrame)

    def test_no_mutation(self, small_df):
        """Входной df не мутируется."""
        original = small_df.copy()
        _ = add_amount_features(small_df)
        pd.testing.assert_frame_equal(small_df, original)

    def test_log_amt(self, small_df):
        out = add_amount_features(small_df)
        assert out["log_amt"].iloc[0] == pytest.approx(np.log1p(10.0), abs=1e-6)
        assert out["log_amt"].iloc[1] == pytest.approx(np.log1p(100.5), abs=1e-6)
        assert np.isnan(out["log_amt"].iloc[4])  # NaN propagates

    def test_cents(self, small_df):
        out = add_amount_features(small_df)
        assert out["amt_cents"].iloc[0] == 0    # 10.00
        assert out["amt_cents"].iloc[1] == 50   # 100.50
        assert out["amt_cents"].iloc[2] == 99   # 99.99
        assert out["amt_cents"].iloc[3] == 25   # 0.25
        assert out["amt_cents"].iloc[4] == -1   # NaN -> -1

    def test_is_round_is_99(self, small_df):
        out = add_amount_features(small_df)
        assert out["is_round"].tolist() == [1, 0, 0, 0, 0]
        assert out["is_99"].tolist() == [0, 0, 1, 0, 0]

    def test_missing_column(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(ValueError, match="TransactionAmt"):
            add_amount_features(df)


class TestTimeFeatures:
    def test_returns_dataframe(self, small_df):
        out = add_time_features(small_df, "2017-11-30")
        assert isinstance(out, pd.DataFrame)

    def test_no_mutation(self, small_df):
        original = small_df.copy()
        _ = add_time_features(small_df, "2017-11-30")
        pd.testing.assert_frame_equal(small_df, original)

    def test_hour_day_of_week(self):
        """base_date=2017-11-30 (Thu), 00:00:00"""
        df = pd.DataFrame({
            "TransactionDT": [
                0,          # Thu 00:00
                3600,       # Thu 01:00
                86400,      # Fri 00:00
                3 * 86400,  # Sun 00:00
            ],
        })
        out = add_time_features(df, "2017-11-30")
        assert out["hour"].tolist() == [0, 1, 0, 0]
        # Thu=3, Fri=4, Sun=6
        assert out["day_of_week"].tolist() == [3, 3, 4, 6]
        assert out["is_weekend"].tolist() == [0, 0, 0, 1]

    def test_missing_column(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(ValueError, match="TransactionDT"):
            add_time_features(df, "2017-11-30")


class TestBasicFeatures:
    def test_returns_dataframe(self, small_df, config):
        """Критерий готовности: add_basic_features возвращает DataFrame"""
        out = add_basic_features(small_df, config)
        assert isinstance(out, pd.DataFrame)

    def test_all_columns_present(self, small_df, config):
        out = add_basic_features(small_df, config)
        for c in BASIC_FEATURE_COLUMNS:
            assert c in out.columns, f"missing {c}"

    def test_no_mutation(self, small_df, config):
        original = small_df.copy()
        _ = add_basic_features(small_df, config)
        pd.testing.assert_frame_equal(small_df, original)

    def test_preserves_original_columns(self, small_df, config):
        out = add_basic_features(small_df, config)
        for c in small_df.columns:
            assert c in out.columns

    def test_config_missing_time(self, small_df):
        with pytest.raises(ValueError, match="time"):
            add_basic_features(small_df, {})
            
from fraud.features import add_day_first, build_uid

class TestDayFirst:
    def test_returns_dataframe(self):
        df = pd.DataFrame({"TransactionDT": [0, 86400], "D1": [0.0, 1.0]})
        out = add_day_first(df)
        assert isinstance(out, pd.DataFrame)

    def test_hand_values(self):
        """txn_day=10, D1=5 -> day_first=5; txn_day=20, D1=5 -> 15."""
        df = pd.DataFrame({
            "TransactionDT": [10 * 86400, 20 * 86400],
            "D1": [5.0, 5.0],
        })
        out = add_day_first(df)
        assert out["day_first"].tolist() == [5.0, 15.0]

    def test_nan_propagates(self):
        """D1=NaN -> day_first=NaN."""
        df = pd.DataFrame({"TransactionDT": [10 * 86400], "D1": [np.nan]})
        out = add_day_first(df)
        assert np.isnan(out["day_first"].iloc[0])

    def test_missing_column(self):
        df = pd.DataFrame({"TransactionDT": [0]})
        with pytest.raises(ValueError, match="D1"):
            add_day_first(df)

    def test_no_mutation(self):
        df = pd.DataFrame({"TransactionDT": [0], "D1": [0.0]})
        original = df.copy()
        _ = add_day_first(df)
        pd.testing.assert_frame_equal(df, original)


class TestBuildUid:
    def test_basic_concatenation(self):
        df = pd.DataFrame({
            "card1": [1, 1, 2],
            "addr1": [10, 10, 20],
            "day_first": [5.0, 5.0, 7.0],
        })
        out = build_uid(df, cols=("card1", "addr1", "day_first"))
        assert out["uid"].iloc[0] == "1|10|5.0"
        assert out["uid"].iloc[1] == "1|10|5.0"   # same uid
        assert out["uid"].iloc[2] == "2|20|7.0"   # different

    def test_nan_becomes_na(self):
        df = pd.DataFrame({
            "card1": [1],
            "addr1": [np.nan],
            "day_first": [5.0],
        })
        out = build_uid(df, cols=("card1", "addr1", "day_first"))
        assert out["uid"].iloc[0] == "1|NA|5.0"

    def test_returns_dataframe(self):
        df = pd.DataFrame({"card1": [1], "addr1": [10], "day_first": [5.0]})
        out = build_uid(df, cols=("card1", "addr1", "day_first"))
        assert isinstance(out, pd.DataFrame)
        assert "uid" in out.columns

    def test_missing_column(self):
        df = pd.DataFrame({"card1": [1]})
        with pytest.raises(ValueError, match="missing"):
            build_uid(df, cols=("card1", "card2"))