# Fraud dynamics by week

**Generated:** 2025-12-08

## Overall

- Total rows: 590,540
- Fraud count: 20,663
- Fraud rate: 3.4990%

## Fraud rate by week

- min: 1.8523% (week 3)
- max: 5.0612% (week 16)
- mean: 3.6109%
- std: 0.6952%

## Split check (time-based 60/20/20)

| split | n | fraud_rate | n_fraud | week_min | week_max |
|---|---|---|---|---|---|
| train | 354,324 | 3.3833% | 11,988 | 0 | 14 |
| val | 118,108 | 3.9041% | 4,611 | 14 | 20 |
| test | 118,108 | 3.4409% | 4,064 | 20 | 26 |

![Fraud by week](figures/fraud_by_week.png)

## Interpretation of per-split stats

- **fraud_rate spread (max - min):** 0.52 п.п. (val 3.90% vs train 3.38%).
  Cramér's V ≈ 0.011 -> negligible effect size. Difference is statistically
  significant only because n = 590K (large-sample artifact of chi-square).
- **money_share in val is elevated:** 5.01% vs 3.53% in train (1.5x).
  Fraud in val period is both more frequent AND larger in amount.
- **test is representative:** fraud_rate 3.44% ~ overall 3.50% ~ train 3.38%.
  Final evaluation on test should be realistic, not inflated.
- **Implication for model selection:** val is "easier" (more positives, larger amounts).
  Hyperparameters tuned on single val split may be slightly optimistic for test.
  Consider `TimeSeriesSplit` for hyperparameter tuning in later iterations.

**Decision:** keep time-based 60/20/20 split unchanged. The val-period spike is a
signal of real drift (assumption A2 / concept drift), not a split bug.