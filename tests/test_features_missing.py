import numpy as np
import pandas as pd
import pytest

from fraud.features_missing import (
    MISSING_COUNTER_COLUMNS,
    add_missing_counters,
    find_group_columns,
)

@pytest.fixture
def small_df():
    return pd.DataFrame({
        "TransactionID": [1, 2, 3, 4],
        "V1": [1.0, np.nan, 3.0, np.nan],
        "V2": [1.0, 2.0, np.nan, np.nan],
        "C1": [1.0, np.nan, np.nan, np.nan],
        "D1": [1.0, 1.0, 1.0, np.nan],
        "M1": ["T", None, "F", None],
        "id_12": [1.0, 2.0, 3.0, np.nan],
        "id-13": [np.nan, np.nan, np.nan, np.nan],
        "isFraud": [0, 1, 0, 1],
    })


class TestGroupSelection:
    def test_finds_v_columns(self, small_df):
        assert find_group_columns(small_df, "V") == ["V1", "V2"]

    def test_finds_id_both_dash_and_underscore(self, small_df):
        """id_12 и id-13 оба находятся."""
        assert set(find_group_columns(small_df, "id")) == {"id_12", "id-13"}

    def test_missing_group_raises(self):
        df = pd.DataFrame({"foo": [1, 2]})
        with pytest.raises(ValueError, match="no columns"):
            find_group_columns(df, "V")

    def test_unknown_group_raises(self, small_df):
        with pytest.raises(ValueError, match="unknown group"):
            find_group_columns(small_df, "Z")


class TestCounters:
    def test_hand_computed(self, small_df):
        """Проверяем row-by-row для маленького примера."""
        out = add_missing_counters(small_df)
        assert out["n_missing_V"].tolist() == [0, 1, 1, 2]
        assert out["n_missing_C"].tolist() == [0, 1, 1, 1]
        assert out["n_missing_D"].tolist() == [0, 0, 0, 1]
        assert out["n_missing_M"].tolist() == [0, 1, 0, 1]
        assert out["n_missing_id"].tolist() == [1, 1, 1, 2]
        # total = сумма
        assert out["n_missing_total"].tolist() == [1, 4, 3, 7]

    def test_returns_dataframe_and_preserves_nan(self, small_df):
        """NaN в исходных колонках НЕ трогаются — политика «оставить NaN»."""
        out = add_missing_counters(small_df)
        assert isinstance(out, pd.DataFrame)
        assert out["V1"].isna().sum() == 2 
        assert out["id-13"].isna().sum() == 4

    def test_no_mutation(self, small_df):
        original = small_df.copy()
        _ = add_missing_counters(small_df)
        pd.testing.assert_frame_equal(small_df, original)

    def test_dtype(self, small_df):
        out = add_missing_counters(small_df)
        for c in MISSING_COUNTER_COLUMNS:
            if c in out.columns:
                assert out[c].dtype == "int16", f"{c} dtype is {out[c].dtype}"

    def test_without_total(self, small_df):
        out = add_missing_counters(small_df, include_total=False)
        assert "n_missing_total" not in out.columns
        assert "n_missing_V" in out.columns

    def test_subset_of_groups(self, small_df):
        out = add_missing_counters(small_df, groups=("V", "id"))
        assert "n_missing_V" in out.columns
        assert "n_missing_id" in out.columns
        assert "n_missing_C" not in out.columns
        assert "n_missing_total" in out.columns 