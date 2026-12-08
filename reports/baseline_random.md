# Baseline 0: random score

**Generated:** 2025-12-08

**Config:** alert_rate = 0.01, fp_cost = $15.0

## Theory

For a random classifier:

- recall @ 1% = alert_rate = 1.0000%  (проверили 1% транзакций -> поймали 1% фрода)
- precision @ 1% = fraud_rate (базовая ставка)
- PR-AUC = fraud_rate (NOT 0.5!)
- ROC-AUC = 0.5

## Observed (val, mean +- std over 20 seeds)

| metric | mean | std | theory |
|---|---|---|---|
| recall | 0.0100 | 0.0013 | 0.0100 |
| precision | 0.0390 | 0.0050 | 0.0390 |
| money_recall | 0.0091 | 0.0019 | 0.0390 |
| pr_auc | 0.0390 | 0.0005 | 0.0390 |
| roc_auc | 0.4984 | 0.0030 | 0.5000 |

## Per-split (single seed=42)

| split   |      n |   n_fraud |   fraud_rate |     recall |   recall_theory |   precision |   precision_theory |   money_recall |    pr_auc |   roc_auc |    expected_cost |   savings |
|:--------|-------:|----------:|-------------:|-----------:|----------------:|------------:|-------------------:|---------------:|----------:|----------:|-----------------:|----------:|
| train   | 354324 |     11988 |    0.0338334 | 0.00867534 |            0.01 |   0.0293537 |          0.0338334 |     0.00651759 | 0.0336272 |  0.497347 |      1.71844e+06 |  -40649.8 |
| val     | 118108 |      4611 |    0.0390405 | 0.0095424  |            0.01 |   0.0372566 |          0.0390405 |     0.00810609 | 0.038763  |  0.500728 | 806721           |  -10601.6 |
| test    | 118108 |      4064 |    0.0344092 | 0.00935039 |            0.01 |   0.0321761 |          0.0344092 |     0.0105647  | 0.0345183 |  0.50004  | 620636           |  -10701.2 |

## Conclusion

Random baseline establishes the **floor**:

- Any model must beat `recall @ 1% > 1.0000%` to be useful.
- Any model must beat `precision @ 1% > fraud_rate` (varies by split).
- Any model must beat `PR-AUC > fraud_rate`.
- `ROC-AUC > 0.5` (but this is weak — ROC-AUC is secondary).
