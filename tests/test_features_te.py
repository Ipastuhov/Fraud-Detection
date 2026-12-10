import numpy as np
import pandas as pd
import pytest

from fraud.features_te import TimeAwareTargetEncoder

@pytest.fixture
def simple_df():
    return pd.DataFrame({
        "cat": ["A", "A", "A"],
        "TransactionDT": [0, 100, 200],
        "isFraud": [1, 0, 1],
    })

class TestNoLeak:
    def test_first_row_uses_prior(self, simple_df):
        enc = TimeAwareTargetEncoder(["cat"], alpha=1.0).fit(simple_df)
        out = enc.transform_train(simple_df)
        prior = simple_df["isFraud"].mean()  
        assert out["cat_te"].iloc[0] == pytest.approx(prior)

    def test_row_does_not_use_own_target(self, simple_df):
        enc = TimeAwareTargetEncoder(["cat"], alpha=1.0).fit(simple_df)
        out = enc.transform_train(simple_df)
        prior = 2 / 3
        expected = (1 + prior * 1) / (1 + 1)
        assert out["cat_te"].iloc[1] == pytest.approx(expected, abs=1e-5)

    def test_row_sees_only_strict_past(self, simple_df):
        """Третья: прошлое = [1, 0], count=2, sum=1."""
        enc = TimeAwareTargetEncoder(["cat"], alpha=1.0).fit(simple_df)
        out = enc.transform_train(simple_df)
        prior = 2 / 3
        expected = (1 + prior * 1) / (2 + 1)
        assert out["cat_te"].iloc[2] == pytest.approx(expected, abs=1e-5)

class TestTies:
    def test_ties_do_not_see_each_other(self):
        df = pd.DataFrame({
            "cat": ["A", "A"],
            "TransactionDT": [100, 100],
            "isFraud": [1, 1],
        })
        enc = TimeAwareTargetEncoder(["cat"], alpha=1.0).fit(df)
        out = enc.transform_train(df)
        prior = 1.0  
        assert out["cat_te"].iloc[0] == pytest.approx(prior)
        assert out["cat_te"].iloc[1] == pytest.approx(prior)

class TestValTest:
    def test_val_uses_all_train(self, simple_df):
        val = pd.DataFrame({
            "cat": ["A", "B"],
            "TransactionDT": [500, 500],
            "isFraud": [0, 0],
        })
        enc = TimeAwareTargetEncoder(["cat"], alpha=1.0).fit(simple_df)
        out = enc.transform(val)
        prior = 2 / 3
        assert out["cat_te"].iloc[0] == pytest.approx((2 + prior * 1) / (3 + 1), abs=1e-5)
        assert out["cat_te"].iloc[1] == pytest.approx(prior)

    def test_fit_train_transform_val_consistency(self, simple_df):
        val = pd.DataFrame({"cat": ["A"], "TransactionDT": [1000], "isFraud": [0]})
        test = pd.DataFrame({"cat": ["A"], "TransactionDT": [2000], "isFraud": [0]})
        enc = TimeAwareTargetEncoder(["cat"], alpha=1.0).fit(simple_df)
        assert enc.transform(val)["cat_te"].iloc[0] == enc.transform(test)["cat_te"].iloc[0]

class TestSmoothing:
    def test_alpha_pulls_toward_prior(self):
        train = pd.DataFrame({
            "cat": ["A"] * 10 + ["B"] * 10,
            "TransactionDT": list(range(10)) + list(range(10)),
            "isFraud": [1] * 10 + [0] * 10, 
        })
        enc_weak = TimeAwareTargetEncoder(["cat"], alpha=0.1).fit(train)
        enc_strong = TimeAwareTargetEncoder(["cat"], alpha=100.0).fit(train)

        val = pd.DataFrame({"cat": ["A"], "TransactionDT": [100], "isFraud": [0]})
        te_weak = enc_weak.transform(val)["cat_te"].iloc[0]
        te_strong = enc_strong.transform(val)["cat_te"].iloc[0]
        prior = train["isFraud"].mean()  # 0.5

        assert te_weak > 0.9           
        assert abs(te_strong - prior) < 0.05 

class TestContract:
    def test_returns_dataframe(self, simple_df):
        enc = TimeAwareTargetEncoder(["cat"]).fit(simple_df)
        out = enc.transform_train(simple_df)
        assert isinstance(out, pd.DataFrame)
        assert "cat_te" in out.columns

    def test_no_mutation(self, simple_df):
        original = simple_df.copy()
        enc = TimeAwareTargetEncoder(["cat"]).fit(simple_df)
        _ = enc.transform_train(simple_df)
        pd.testing.assert_frame_equal(simple_df, original)

    def test_transform_before_fit_raises(self):
        enc = TimeAwareTargetEncoder(["cat"])
        with pytest.raises(RuntimeError, match="not fitted"):
            enc.transform(pd.DataFrame({"cat": ["A"]}))

    def test_missing_column(self, simple_df):
        with pytest.raises(ValueError, match="missing_col"):
            TimeAwareTargetEncoder(["cat", "missing_col"]).fit(simple_df)