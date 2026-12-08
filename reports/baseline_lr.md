# Baseline 2: Logistic Regression on simple numeric features

**Generated:** 2025-12-08

**Config:** alert_rate = 0.01, fp_cost = $15.0

**Pipeline:** SimpleImputer(median) -> StandardScaler -> LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000)

**Features:** 39 numeric columns (TransactionAmt, TransactionDT, card1-card5, C1-C14, D1-D15, addr1-2, dist1-2)

## Val metrics (LR)

| metric | value |
|---|---|
| alert_rate | 0.01 |
| threshold | 0.9205579314263005 |
| n | 118108 |
| n_alerts | 1181 |
| n_fraud | 4611 |
| total_fraud_amount | 796119.875 |
| pr_auc | 0.23314328626785474 |
| roc_auc | 0.8053113018786505 |
| precision | 0.45300592718035565 |
| recall | 0.11602689221427022 |
| money_recall | 0.06322324275970459 |
| expected_cost | 755476.5625 |
| savings | 40643.3125 |
| savings_pct | 0.051051749587334445 |

## Comparison on val

| model   |   precision |     recall |   money_recall |    pr_auc |   roc_auc |
|:--------|------------:|-----------:|---------------:|----------:|----------:|
| random  |    0.03895  | 0.00997614 |     0.00760013 | 0.0383494 |  0.494788 |
| amount  |    0.042337 | 0.0108436  |     0.121445   | 0.0478692 |  0.505897 |
| LR      |    0.453006 | 0.116027   |     0.0632232  | 0.233143  |  0.805311 |

## Top-15 features by |coefficient|

| feature   |       coef |   abs_coef |
|:----------|-----------:|-----------:|
| C14       | -12.6973   |  12.6973   |
| C11       |   9.92561  |   9.92561  |
| C12       |  -6.23078  |   6.23078  |
| C4        |   5.6719   |   5.6719   |
| C8        |   2.7038   |   2.7038   |
| C10       |   2.5051   |   2.5051   |
| C9        |   1.92094  |   1.92094  |
| C6        |  -1.4668   |   1.4668   |
| C2        |  -1.44054  |   1.44054  |
| C13       |   1.03416  |   1.03416  |
| C7        |  -0.59136  |   0.59136  |
| D2        |  -0.571799 |   0.571799 |
| C3        |  -0.496069 |   0.496069 |
| card3     |   0.40009  |   0.40009  |
| D3        |  -0.291342 |   0.291342 |

## Readiness

Pipeline trains on train, evaluates on val. Done.
