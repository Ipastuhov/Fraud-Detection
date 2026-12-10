from __future__ import annotations
from typing import Iterable
import numpy as np
import pandas as pd

class TimeAwareTargetEncoder:
    def __init__(
        self,
        cols: Iterable[str],
        alpha: float = 20.0,
        target_col: str = "isFraud",
        time_col: str = "TransactionDT",
    ) -> None:
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.cols = list(cols)
        self.alpha = float(alpha)
        self.target_col = target_col
        self.time_col = time_col
        self.prior_: float | None = None
        self.train_stats_: dict[str, dict] = {}
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "TimeAwareTargetEncoder":
        for c in [*self.cols, self.target_col, self.time_col]:
            if c not in train_df.columns:
                raise ValueError(f"missing column: {c}")

        self.prior_ = float(train_df[self.target_col].mean())
        self.train_stats_ = {}
        for c in self.cols:
            g = train_df.groupby(c, observed=True, dropna=False)[self.target_col].agg(["sum", "count"])
            self.train_stats_[c] = g.to_dict("index")

        self._fitted = True
        return self

    def transform_train(self, train_df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("not fitted")
        out = pd.DataFrame(index=train_df.index)
        for c in self.cols:
            out[f"{c}_te"] = self._expanding_encode(train_df, c).astype("float32")
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("not fitted")
        out = pd.DataFrame(index=df.index)
        for c in self.cols:
            out[f"{c}_te"] = self._static_encode(df, c).astype("float32")
        return out

    def _expanding_encode(self, df: pd.DataFrame, col: str) -> pd.Series:
        prior = self.prior_
        alpha = self.alpha

        work = df[[col, self.time_col, self.target_col]].copy()
        work = work.reset_index()
        work = work.sort_values([col, self.time_col], kind="mergesort")

        agg = (
            work.groupby([col, self.time_col], observed=True, dropna=False)
            .agg(group_sum=(self.target_col, "sum"), group_cnt=(self.target_col, "size"))
            .reset_index()
        )
        agg = agg.sort_values([col, self.time_col], kind="mergesort")

        agg["cum_sum"] = agg.groupby(col, observed=True, dropna=False)["group_sum"].cumsum()
        agg["cum_cnt"] = agg.groupby(col, observed=True, dropna=False)["group_cnt"].cumsum()

        agg["prev_sum"] = agg.groupby(col, observed=True, dropna=False)["cum_sum"].shift(1).fillna(0.0)
        agg["prev_cnt"] = agg.groupby(col, observed=True, dropna=False)["cum_cnt"].shift(1).fillna(0.0)

        agg["encoded"] = (agg["prev_sum"] + prior * alpha) / (agg["prev_cnt"] + alpha)

        work = work.merge(agg[[col, self.time_col, "encoded"]], on=[col, self.time_col], how="left")
        work = work.set_index("index").sort_index()

        result = work["encoded"]
        result.index = df.index
        return result

    def _static_encode(self, df: pd.DataFrame, col: str) -> pd.Series:
        prior = self.prior_
        alpha = self.alpha
        stats = self.train_stats_[col]

        def enc(v):
            if pd.isna(v):
                return prior
            s = stats.get(v)
            if s is None:
                return prior
            return (s["sum"] + prior * alpha) / (s["count"] + alpha)

        result = df[col].map(enc).astype("float32")
        result.index = df.index
        return result