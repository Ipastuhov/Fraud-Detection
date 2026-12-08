"""Time-based train/val/test split.

Split by TransactionDT order (no shuffle) to prevent temporal leakage.
See docs/decisions.md: "Схема разбиения: time-based 60/20/20 по TransactionDT".
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

SplitName = Literal["train", "val", "test"]
SPLIT_NAMES: tuple[SplitName, ...] = ("train", "val", "test")

FRAC_TOLERANCE = 1e-6


def time_split(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    time_col: str = "TransactionDT",
    id_col: str = "TransactionID",
) -> dict[SplitName, pd.DataFrame]:
    """Split df into train/val/test by time_col order (no shuffle).

    Boundaries are by row index after sorting by time_col, NOT by date.
    This guarantees exact fractions even when transaction density varies.

    Parameters
    ----------
    df : pd.DataFrame
        Data to split. Must contain time_col and id_col.
    train_frac, val_frac, test_frac : float
        Fractions in (0, 1); must sum to 1.0 (tolerance 1e-6).
    time_col : str
        Time column to sort by. Default: "TransactionDT".
    id_col : str
        ID column for validation. Default: "TransactionID".

    Returns
    -------
    dict with keys "train", "val", "test", each a pd.DataFrame with a clean
    RangeIndex (0..n-1 per split).

    Raises
    ------
    ValueError
        - fractions invalid or don't sum to 1
        - required columns missing
        - duplicate id_col values
        - any split is empty
        - time boundaries violated (train.max > val.min or val.max > test.min)
    """
    # 1. Validate fractions
    fracs = {"train": train_frac, "val": val_frac, "test": test_frac}
    for name, f in fracs.items():
        if not (0.0 < f < 1.0):
            raise ValueError(f"{name}_frac must be in (0, 1), got {f}")
    total = sum(fracs.values())
    if abs(total - 1.0) > FRAC_TOLERANCE:
        raise ValueError(f"fractions must sum to 1.0, got {total:.6f}")

    # 2. Validate columns
    for col in (time_col, id_col):
        if col not in df.columns:
            raise ValueError(f"missing required column: {col}")

    # 3. Validate no duplicate IDs
    if df[id_col].duplicated().any():
        n_dup = int(df[id_col].duplicated().sum())
        raise ValueError(f"{n_dup} duplicate values in {id_col}")

    # 4. Sort by time_col (skip if already sorted)
    if df[time_col].is_monotonic_increasing:
        df_sorted = df.reset_index(drop=True)
    else:
        df_sorted = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)

    # 5. Split by index; test gets the remainder to guarantee sum == n
    n = len(df_sorted)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train = df_sorted.iloc[:n_train].copy()
    val = df_sorted.iloc[n_train : n_train + n_val].copy()
    test = df_sorted.iloc[n_train + n_val :].copy()

    # 6. Post-conditions
    parts: dict[SplitName, pd.DataFrame] = {"train": train, "val": val, "test": test}
    for name, part in parts.items():
        if len(part) == 0:
            raise ValueError(f"empty {name} split (check fractions and data size)")

    if train[time_col].max() > val[time_col].min():
        raise ValueError("train/val time boundary violated: train.max > val.min")
    if val[time_col].max() > test[time_col].min():
        raise ValueError("val/test time boundary violated: val.max > test.min")

    if len(train) + len(val) + len(test) != n:
        raise ValueError("split sizes don't sum to total - bug")

    return parts


def time_split_from_config(
    df: pd.DataFrame,
    config: dict,
    time_col: str = "TransactionDT",
    id_col: str = "TransactionID",
) -> dict[SplitName, pd.DataFrame]:
    """Thin wrapper: read fractions from config["split"] and call time_split.

    Expected config structure (see configs/config.yaml):
        split:
          train_frac: 0.6
          val_frac: 0.2
          test_frac: 0.2
    """
    if "split" not in config:
        raise ValueError("config missing 'split' section")
    s = config["split"]
    return time_split(
        df,
        train_frac=float(s["train_frac"]),
        val_frac=float(s["val_frac"]),
        test_frac=float(s["test_frac"]),
        time_col=time_col,
        id_col=id_col,
    )


def summarize_splits(
    splits: dict[SplitName, pd.DataFrame],
    time_col: str = "TransactionDT",
    target_col: str = "isFraud",
) -> pd.DataFrame:
    """Return a summary table: sizes, share, time bounds, fraud_rate."""
    total = sum(len(p) for p in splits.values())
    rows = []
    for name in SPLIT_NAMES:
        part = splits[name]
        row = {
            "split": name,
            "n": len(part),
            "share": len(part) / total,
            "dt_min": part[time_col].min(),
            "dt_max": part[time_col].max(),
        }
        if target_col in part.columns:
            row["n_fraud"] = int(part[target_col].sum())
            row["fraud_rate"] = float(part[target_col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def save_splits_manifest(
    splits: dict[SplitName, pd.DataFrame],
    path: str | Path,
    id_col: str = "TransactionID",
) -> pd.DataFrame:
    """Save TransactionID + split label to parquet (reproducible split).

    Returns the manifest DataFrame.
    """
    rows = []
    for name in SPLIT_NAMES:
        part = splits[name]
        if id_col not in part.columns:
            raise ValueError(f"missing {id_col} in {name} split")
        rows.append(
            pd.DataFrame({id_col: part[id_col].values, "split": name})
        )
    manifest = pd.concat(rows, ignore_index=True)

    if manifest[id_col].duplicated().any():
        raise ValueError(f"duplicate {id_col} in manifest - bug in split")
    if len(manifest) != sum(len(s) for s in splits.values()):
        raise ValueError("manifest size != sum of split sizes")

    manifest["split"] = manifest["split"].astype("category")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(path, index=False)
    return manifest


def load_splits_manifest(
    path: str | Path,
    id_col: str = "TransactionID",
) -> pd.DataFrame:
    """Load split manifest from parquet."""
    return pd.read_parquet(path, columns=[id_col, "split"])