"""Общие pytest-фикстуры для тестов fraud-detection."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

# Корень проекта (на уровень выше tests/)
ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def config() -> dict:
    """Загружает configs/config.yaml один раз за сессию."""
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def small_df() -> pd.DataFrame:
    """100 строк, TransactionDT строго возрастает (i*10), 5 фродов.

    Используется в unit-тестах: быстрый, детерминированный,
    без ties (связанных значений TransactionDT).
    """
    return pd.DataFrame({
        "TransactionID": range(100),
        "TransactionDT": [i * 10 for i in range(100)],
        "isFraud": [1 if i in {3, 17, 42, 67, 91} else 0 for i in range(100)],
    })


@pytest.fixture
def small_df_with_ties() -> pd.DataFrame:
    """100 строк, есть ties на границах train/val (индексы 59/60) и val/test (79/80).
    Нужен для проверки: split не должен падать, если на границе
    две транзакции в одну секунду (train.max == val.min).
    """
    dt = [i * 10 for i in range(100)]
    dt[60] = dt[59]  # tie на границе train/val
    dt[80] = dt[79]  # tie на границе val/test
    return pd.DataFrame({
        "TransactionID": range(100),
        "TransactionDT": dt,
        "isFraud": [0] * 100,
    })


@pytest.fixture
def real_train_df() -> pd.DataFrame:
    """Реальный train.parquet. Skip, если файла нет (запустите 01_load_and_check)."""
    path = ROOT / "data" / "interim" / "train.parquet"
    if not path.exists():
        pytest.skip(f"{path} не найден — запустите 01_load_and_check.ipynb")
    return pd.read_parquet(path)