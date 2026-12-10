from __future__ import annotations
from typing import Iterable
import pandas as pd

GROUP_PATTERNS: dict[str, callable] = {
    "V":  lambda c: len(c) > 1 and c[0] == "V" and c[1:].isdigit(),
    "id": lambda c: c.startswith(("id_", "id-")),
    "D":  lambda c: len(c) > 1 and c[0] == "D" and c[1:].isdigit(),
    "M":  lambda c: len(c) > 1 and c[0] == "M" and c[1:].isdigit(),
    "C":  lambda c: len(c) > 1 and c[0] == "C" and c[1:].isdigit(),
}

def find_group_columns(df: pd.DataFrame, group: str) -> list[str]:
    if group not in GROUP_PATTERNS:
        raise ValueError(f"unknown group: {group}. Available: {list(GROUP_PATTERNS)}")
    pattern = GROUP_PATTERNS[group]
    cols = [c for c in df.columns if pattern(c)]
    if not cols:
        raise ValueError(f"no columns matched for group '{group}'")
    return cols


def add_missing_counters(
    df: pd.DataFrame,
    groups: Iterable[str] = ("V", "id", "D", "M", "C"),
    include_total: bool = True,
) -> pd.DataFrame:
    out = df.copy()
    group_cols: dict[str, list[str]] = {}
    for g in groups:
        cols = find_group_columns(out, g)
        out[f"n_missing_{g}"] = out[cols].isna().sum(axis=1).astype("int16")
        group_cols[g] = cols

    if include_total:
        all_group_cols = sum(group_cols.values(), [])
        out["n_missing_total"] = (
            out[all_group_cols].isna().sum(axis=1).astype("int16")
        )

    return out


MISSING_COUNTER_COLUMNS: list[str] = [
    "n_missing_V", "n_missing_id", "n_missing_D", "n_missing_M", "n_missing_C",
    "n_missing_total",
]