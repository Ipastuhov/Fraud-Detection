# Baseline 1: score = TransactionAmt

**Generated:** 2025-12-08

**Config:** alert_rate = 0.01, fp_cost = $15.0

## Rule

Score = `TransactionAmt`. Flag top 1% by amount. No training.

## Per-split

| split   |      n |   n_fraud |   fraud_rate |   n_alerts |   precision |     recall |   money_recall |    pr_auc |   roc_auc |    expected_cost |   savings |   savings_pct |
|:--------|-------:|----------:|-------------:|-----------:|------------:|-----------:|---------------:|----------:|----------:|-----------------:|----------:|--------------:|
| train   | 354324 |     11988 |    0.0338334 |       3543 |   0.0174993 | 0.00517184 |      0.0648991 | 0.0364296 |  0.500354 |      1.62112e+06 |   56672.1 |     0.0337778 |
| val     | 118108 |      4611 |    0.0390405 |       1181 |   0.042337  | 0.0108436  |      0.121445  | 0.0478692 |  0.505897 | 716400           |   79719.7 |     0.100135  |
| test    | 118108 |      4064 |    0.0344092 |       1181 |   0.0287892 | 0.00836614 |      0.0975741 | 0.0364681 |  0.479652 | 567626           |   42308.8 |     0.0693662 |

## Val: comparison vs random baseline

| metric       |   random_baseline |   amount_baseline |   lift_vs_random |
|:-------------|------------------:|------------------:|-----------------:|
| recall       |             0.01  |         0.0108436 |          1.08436 |
| precision    |             0.039 |         0.042337  |          1.08556 |
| money_recall |             0.039 |         0.121445  |          3.11397 |
| pr_auc       |             0.039 |         0.0478692 |          1.22742 |
| roc_auc      |             0.5   |         0.505897  |          1.01179 |

## Alert-rate sweep (val)

|   alert_rate |   n_alerts |   precision |     recall |   money_recall |    pr_auc |   expected_cost |   savings |
|-------------:|-----------:|------------:|-----------:|---------------:|----------:|----------------:|----------:|
|        0.001 |        118 |   0.0677966 | 0.00173498 |      0.0348853 | 0.0478692 |          769997 |   26122.9 |
|        0.002 |        236 |   0.0508475 | 0.00260247 |      0.0486273 | 0.0478692 |          760767 |   35353.2 |
|        0.005 |        590 |   0.0322034 | 0.00412058 |      0.0672953 | 0.0478692 |          751110 |   45010.1 |
|        0.01  |       1181 |   0.042337  | 0.0108436  |      0.121445  | 0.0478692 |          716400 |   79719.7 |
|        0.02  |       2362 |   0.096105  | 0.0492301  |      0.331797  | 0.0478692 |          563994 |  232126   |
|        0.05  |       5905 |   0.0868755 | 0.111256   |      0.518328  | 0.0478692 |          464349 |  331771   |

## Conclusions

- `money_recall > recall`: amount-based rule catches larger frauds than random would.
- The lift vs random quantifies how much signal is in amount alone.
- This is the floor any ML model must beat.
- The threshold sweep shows at which alert_rate the rule is cost-positive.
