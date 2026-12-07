# TransactionAmt and cents analysis

**Generated:** 2026-12-08 01:37

## Summary by class

| class | n | mean | median | p95 | p99 | max |
|---|---|---|---|---|---|---|
| normal | 569,877 | $134.51 | $68.50 | $435.00 | $1,104.00 | $31,937.39 |
| fraud | 20,663 | $149.24 | $75.00 | $500.00 | $994.00 | $5,191.00 |

## Cents: top-10 most frequent values

| cents | n | share | fraud_rate |
|---|---|---|---|
| 0 | 305,631 | 51.75% | 3.5857% |
| 95 | 169,471 | 28.70% | 0.7488% |
| 50 | 21,931 | 3.71% | 1.9242% |
| 97 | 8,151 | 1.38% | 2.0243% |
| 99 | 5,576 | 0.94% | 2.5287% |
| 47 | 2,220 | 0.38% | 3.0631% |
| 36 | 1,333 | 0.23% | 10.6527% |
| 35 | 1,168 | 0.20% | 12.3288% |
| 71 | 1,164 | 0.20% | 12.9725% |
| 53 | 1,091 | 0.18% | 9.8992% |

## Interpretation

- Log-scale distribution: see `figures/amt_distribution.png`
- Fraud rate by amt decile: see `figures/fraud_rate_by_amt_decile.png`
- Fraud rate by cents: see `figures/fraud_rate_by_cents.png`
