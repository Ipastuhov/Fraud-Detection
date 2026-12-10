import numpy as np
import pandas as pd
import pytest
from fraud.features_freq import FrequencyEncoder

class TestFitTransform:
    def test_hand_computed(self):
        """train: a=3/5, b=1/5, c=1/5."""
        train = pd.DataFrame({"x": ["a", "a", "b", "c", "a"]})
        enc = FrequencyEncoder(["x"]).fit(train)
        out = enc.transform(train)
        assert out["x_freq"].tolist() == pytest.approx([0.6, 0.6, 0.2, 0.2, 0.6])

    def test_returns_dataframe(self):
        train = pd.DataFrame({"x": ["a", "b"]})
        enc = FrequencyEncoder(["x"]).fit(train)
        out = enc.transform(train)
        assert isinstance(out, pd.DataFrame)
        assert "x_freq" in out.columns
        assert "x" in out.columns 

    def test_no_mutation(self):
        train = pd.DataFrame({"x": ["a", "b"]})
        original = train.copy()
        enc = FrequencyEncoder(["x"]).fit(train)
        _ = enc.transform(train)
        pd.testing.assert_frame_equal(train, original)

class TestFitOnTrainOnly:

    def test_val_uses_train_frequencies(self):
        train = pd.DataFrame({"x": ["a", "a", "b", "c"]})  # a=0.5
        val = pd.DataFrame({"x": ["a", "a", "a", "a"]})   # в val все a
        enc = FrequencyEncoder(["x"]).fit(train)
        out = enc.transform(val)
        # если бы fit был на val, было бы 1.0 -> это был бы leakage
        assert (out["x_freq"] == 0.5).all()

    def test_fit_train_different_from_fit_train_val(self):
        train = pd.DataFrame({"x": ["a", "b"]})         # a=0.5, b=0.5
        val = pd.DataFrame({"x": ["a", "a", "a"]})      # в val все a

        enc_train = FrequencyEncoder(["x"]).fit(train)
        freq_train = enc_train.maps_["x"]["a"]          # 0.5

        combined = pd.concat([train, val], ignore_index=True)
        enc_combined = FrequencyEncoder(["x"]).fit(combined)
        freq_combined = enc_combined.maps_["x"]["a"]    # 4/5 = 0.8

        assert freq_train != freq_combined
        assert freq_train == 0.5
        assert freq_combined == 0.8

    def test_transform_val_test_consistent(self):
        train = pd.DataFrame({"x": ["a", "a", "b"]})  # a=2/3
        enc = FrequencyEncoder(["x"]).fit(train)
        val = pd.DataFrame({"x": ["a"]})
        test = pd.DataFrame({"x": ["a"]})
        assert enc.transform(val)["x_freq"].iloc[0] == enc.transform(test)["x_freq"].iloc[0]
        assert enc.transform(val)["x_freq"].iloc[0] == pytest.approx(2 / 3)

class TestUnseenAndNaN:
    def test_unseen_gets_unseen_value(self):
        train = pd.DataFrame({"x": ["a", "b"]})
        val = pd.DataFrame({"x": ["a", "z_unseen"]})
        enc = FrequencyEncoder(["x"]).fit(train)
        out = enc.transform(val)
        assert out["x_freq"].iloc[0] == 0.5
        assert out["x_freq"].iloc[1] == 0.0

    def test_unseen_custom_value(self):
        train = pd.DataFrame({"x": ["a", "b"]})
        val = pd.DataFrame({"x": ["z"]})
        enc = FrequencyEncoder(["x"], unseen_value=-1.0).fit(train)
        assert enc.transform(val)["x_freq"].iloc[0] == -1.0

    def test_nan_in_train_preserved(self):
        train = pd.DataFrame({"x": ["a", "a", None, None]})
        val = pd.DataFrame({"x": ["a", None]})
        enc = FrequencyEncoder(["x"]).fit(train)
        out = enc.transform(val)
        assert out["x_freq"].iloc[0] == 0.5   # a
        assert out["x_freq"].iloc[1] == 0.5   # NaN, частота по train

    def test_nan_not_in_train(self):
        train = pd.DataFrame({"x": ["a", "b"]})
        val = pd.DataFrame({"x": ["a", None]})
        enc = FrequencyEncoder(["x"]).fit(train)
        out = enc.transform(val)
        assert out["x_freq"].iloc[1] == 0.0

class TestContract:
    def test_transform_before_fit_raises(self):
        enc = FrequencyEncoder(["x"])
        with pytest.raises(RuntimeError, match="not fitted"):
            enc.transform(pd.DataFrame({"x": ["a"]}))

    def test_missing_column_in_fit(self):
        enc = FrequencyEncoder(["x", "y"])
        with pytest.raises(ValueError, match="missing"):
            enc.fit(pd.DataFrame({"x": ["a"]}))

    def test_category_dtype(self):
        """Работает и для pandas category dtype."""
        train = pd.DataFrame({"x": pd.Categorical(["a", "a", "b"])})
        enc = FrequencyEncoder(["x"]).fit(train)
        out = enc.transform(train)
        assert out["x_freq"].tolist() == pytest.approx([2 / 3, 2 / 3, 1 / 3])