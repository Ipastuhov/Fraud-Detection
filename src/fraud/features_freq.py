from __future__ import annotations
from typing import Iterable
import numpy as np
import pandas as pd

BASE_FREQ_COLS: list[str] = [
    "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2",
    "P_emaildomain", "R_emaildomain",
    "DeviceType", "DeviceInfo",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
]

class FrequencyEncoder:

    def __init__(
        self,
        cols: Iterable[str],
        suffix: str = "_freq",
        unseen_value: float = 0.0,
        normalize: bool = True,
    ) -> None:
        self.cols = list(cols)
        self.suffix = suffix
        self.unseen_value = float(unseen_value)
        self.normalize = bool(normalize)
        self.maps_: dict[str, dict] = {}
        self.nan_freq_: dict[str, float] = {}
        self.n_train_: int = 0
        self._fitted: bool = False

    def fit(self, df: pd.DataFrame) -> "FrequencyEncoder":
        missing = [c for c in self.cols if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")

        self.maps_ = {}
        self.nan_freq_ = {}
        self.n_train_ = len(df)

        for c in self.cols:
            s = df[c].astype("object") 
            is_na = s.isna()
            non_null = s[~is_na]
            counts = non_null.value_counts(normalize=False) 
            if self.normalize:
                counts = counts / len(df)   
            self.maps_[c] = counts.to_dict()
            n_nan = int(is_na.sum())
            self.nan_freq_[c] = (
                float(n_nan / len(df)) if self.normalize else float(n_nan)
            )

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("FrequencyEncoder not fitted; call .fit() first")

        out = df.copy()
        for c in self.cols:
            new_col = f"{c}{self.suffix}"
            s = out[c].astype("object")
            is_na = s.isna()

            mapped = s.map(self.maps_[c])
            mapped = mapped.fillna(self.unseen_value)

            if self.nan_freq_[c] > 0:
                mapped = mapped.mask(is_na, self.nan_freq_[c])

            out[new_col] = mapped.astype("float32")
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)