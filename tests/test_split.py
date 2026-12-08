"""Тесты для fraud.split.time_split и связанных функций.

Запуск:
    pytest -v                          # только unit (быстро)
    pytest -v -m integration           # только integration (медленнее)
    pytest -v -o addopts=""            # все тесты (PowerShell-friendly)
"""
import pandas as pd
import pytest

from fraud.split import (
    load_splits_manifest,
    save_splits_manifest,
    summarize_splits,
    time_split,
    time_split_from_config,
)

# ---------- Гарантия 1: размеры частей ----------

class TestSizes:
    def test_train_size(self, small_df):
        """train = 60% от 100 строк."""
        splits = time_split(small_df, 0.6, 0.2, 0.2)
        assert len(splits["train"]) == 60

    def test_val_size(self, small_df):
        """val = 20% от 100 строк."""
        splits = time_split(small_df, 0.6, 0.2, 0.2)
        assert len(splits["val"]) == 20

    def test_test_size(self, small_df):
        """test = 20% от 100 строк."""
        splits = time_split(small_df, 0.6, 0.2, 0.2)
        assert len(splits["test"]) == 20

    def test_sizes_sum_to_total(self, small_df):
        """Сумма размеров = общее число строк (без потерь)."""
        splits = time_split(small_df, 0.6, 0.2, 0.2)
        assert sum(len(s) for s in splits.values()) == len(small_df)

# ---------- Гарантия 2: нет пересечения TransactionID ----------

class TestNoOverlap:
    def test_train_val_disjoint(self, small_df):
        """train и val не делят ни одного TransactionID."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        assert set(s["train"]["TransactionID"]).isdisjoint(set(s["val"]["TransactionID"]))

    def test_train_test_disjoint(self, small_df):
        """train и test не делят ни одного TransactionID."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        assert set(s["train"]["TransactionID"]).isdisjoint(set(s["test"]["TransactionID"]))

    def test_val_test_disjoint(self, small_df):
        """val и test не делят ни одного TransactionID."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        assert set(s["val"]["TransactionID"]).isdisjoint(set(s["test"]["TransactionID"]))

    def test_union_covers_all_ids(self, small_df):
        """Объединение train+val+test = все TransactionID (никто не потерян)."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        union = (
            set(s["train"]["TransactionID"])
            | set(s["val"]["TransactionID"])
            | set(s["test"]["TransactionID"])
        )
        assert union == set(small_df["TransactionID"])

# ---------- Гарантия 3: границы времени ----------

class TestTimeBoundaries:
    def test_train_max_le_val_min(self, small_df):
        """max(train) <= min(val): время не идёт назад между train и val."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        assert s["train"]["TransactionDT"].max() <= s["val"]["TransactionDT"].min()

    def test_val_max_le_test_min(self, small_df):
        """max(val) <= min(test): время не идёт назад между val и test."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        assert s["val"]["TransactionDT"].max() <= s["test"]["TransactionDT"].min()

    def test_strict_inequality_when_no_ties(self, small_df):
        """Если ties нет — границы строго возрастают (<)."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        assert s["train"]["TransactionDT"].max() < s["val"]["TransactionDT"].min()
        assert s["val"]["TransactionDT"].max() < s["test"]["TransactionDT"].min()

    def test_ties_allowed_at_boundary(self, small_df_with_ties):
        """Если таймстемпы совпадают на границе — split не падает."""
        s = time_split(small_df_with_ties, 0.6, 0.2, 0.2)
        assert s["train"]["TransactionDT"].max() == s["val"]["TransactionDT"].min()

# ---------- Порядок внутри частей ----------

class TestOrdering:
    def test_within_split_monotonic(self, small_df):
        """Внутри каждой части TransactionDT монотонно возрастает."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        for name in ("train", "val", "test"):
            assert s[name]["TransactionDT"].is_monotonic_increasing, f"{name} не отсортирован"

    def test_unsorted_input_is_sorted(self, small_df):
        """Даже если на вход подали перемешанный df — split сортирует."""
        shuffled = small_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        s = time_split(shuffled, 0.6, 0.2, 0.2)
        for name in ("train", "val", "test"):
            assert s[name]["TransactionDT"].is_monotonic_increasing, f"{name} не отсортирован"

# ---------- Валидация входных данных ----------

class TestValidationErrors:
    def test_fractions_sum_too_high(self, small_df):
        """Сумма долей > 1 -> ValueError."""
        with pytest.raises(ValueError, match="sum to 1"):
            time_split(small_df, 0.5, 0.3, 0.3)

    def test_fractions_sum_too_low(self, small_df):
        """Сумма долей < 1 -> ValueError."""
        with pytest.raises(ValueError, match="sum to 1"):
            time_split(small_df, 0.5, 0.2, 0.2)

    def test_fraction_out_of_range(self, small_df):
        """Доля вне (0, 1) -> ValueError (например, 1.0 недопустимо)."""
        with pytest.raises(ValueError, match="must be in"):
            time_split(small_df, 1.0, 0.0, 0.0)

    def test_negative_fraction(self, small_df):
        """Отрицательная доля -> ValueError."""
        with pytest.raises(ValueError, match="must be in"):
            time_split(small_df, 1.2, -0.1, -0.1)

    def test_missing_time_column(self, small_df):
        """Нет TransactionDT -> ValueError с упоминанием колонки."""
        df = small_df.drop(columns=["TransactionDT"])
        with pytest.raises(ValueError, match="TransactionDT"):
            time_split(df, 0.6, 0.2, 0.2)

    def test_missing_id_column(self, small_df):
        """Нет TransactionID -> ValueError с упоминанием колонки."""
        df = small_df.drop(columns=["TransactionID"])
        with pytest.raises(ValueError, match="TransactionID"):
            time_split(df, 0.6, 0.2, 0.2)

    def test_duplicate_ids_raise(self, small_df):
        """Дубли TransactionID -> ValueError."""
        df = small_df.copy()
        df.loc[1, "TransactionID"] = df.loc[0, "TransactionID"]
        with pytest.raises(ValueError, match="duplicate"):
            time_split(df, 0.6, 0.2, 0.2)

# ---------- Manifest ----------

class TestManifest:
    def test_manifest_size(self, small_df, tmp_path):
        """Manifest содержит столько же строк, сколько исходный df."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        manifest = save_splits_manifest(s, tmp_path / "splits.parquet")
        assert len(manifest) == len(small_df)

    def test_manifest_ids_unique(self, small_df, tmp_path):
        """Все TransactionID в manifest уникальны."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        manifest = save_splits_manifest(s, tmp_path / "splits.parquet")
        assert manifest["TransactionID"].is_unique

    def test_manifest_roundtrip(self, small_df, tmp_path):
        """save -> load даёт те же категории и число строк."""
        s = time_split(small_df, 0.6, 0.2, 0.2)
        save_splits_manifest(s, tmp_path / "splits.parquet")
        loaded = load_splits_manifest(tmp_path / "splits.parquet")
        assert set(loaded["split"].unique()) == {"train", "val", "test"}
        assert len(loaded) == len(small_df)

# ---------- Интеграционные тесты (на реальных данных) ----------

@pytest.mark.integration
class TestRealData:
    def test_expected_sizes(self, real_train_df, config):
        """На реальном train.parquet размеры = 354324 / 118108 / 118108."""
        s = time_split_from_config(real_train_df, config)
        assert len(s["train"]) == 354_324
        assert len(s["val"]) == 118_108
        assert len(s["test"]) == 118_108
        assert sum(len(x) for x in s.values()) == 590_540

    def test_no_overlap_real(self, real_train_df, config):
        """На реальных данных нет пересечения TransactionID между частями."""
        s = time_split_from_config(real_train_df, config)
        assert set(s["train"]["TransactionID"]).isdisjoint(set(s["val"]["TransactionID"]))
        assert set(s["train"]["TransactionID"]).isdisjoint(set(s["test"]["TransactionID"]))
        assert set(s["val"]["TransactionID"]).isdisjoint(set(s["test"]["TransactionID"]))

    def test_time_boundaries_real(self, real_train_df, config):
        """На реальных данных границы времени монотонны."""
        s = time_split_from_config(real_train_df, config)
        assert s["train"]["TransactionDT"].max() <= s["val"]["TransactionDT"].min()
        assert s["val"]["TransactionDT"].max() <= s["test"]["TransactionDT"].min()

    def test_fraud_rate_reasonable(self, real_train_df, config):
        """Доля фрода в каждой части в разумных пределах (2%..6%)."""
        s = time_split_from_config(real_train_df, config)
        for name in ("train", "val", "test"):
            fr = s[name]["isFraud"].mean()
            assert 0.02 < fr < 0.06, f"{name} fraud_rate={fr:.4f} вне ожидаемого диапазона"