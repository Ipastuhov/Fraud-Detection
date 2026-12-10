# Missing values for boosting: keep NaN + counters

**Generated:** 2025-12-08

**Config:** alert_rate = 0.01, fp_cost = $15.0

## Policy

- For LightGBM/CatBoost: keep NaN as-is (native handling).
- For LR: median imputer in Pipeline (as in baseline 2).
- Add row-wise counters `n_missing_<group>` + `n_missing_total`.

## Val comparison

|       | model         |     pr_auc |     roc_auc |   precision |       recall |   money_recall |   savings |
|:------|:--------------|-----------:|------------:|------------:|-------------:|---------------:|----------:|
| 0     | LGBM_base     | 0.577558   | 0.912659    |  0.91956    |  0.235524    |     0.127019   |  99697    |
| 1     | LGBM_counters | 0.579939   | 0.912793    |  0.917019   |  0.234873    |     0.11795    |  92432.1  |
| delta | delta         | 0.00238073 | 0.000134042 | -0.00254022 | -0.000650618 |    -0.00906885 |  -7264.88 |

## Feature importance: missing counters

- `n_missing_V`: rank 50 / 384
- `n_missing_id`: rank 56 / 384
- `n_missing_D`: rank 73 / 384
- `n_missing_M`: rank 141 / 384
- `n_missing_C`: rank 333 / 384
- `n_missing_total`: rank 28 / 384

## Conclusion

- PR-AUC lift: 1.004x (0.5776 -> 0.5799).
- Recall @ 1% delta: -0.0007.
- If lift small (~1.00) and counters rank low -> drop counters, LightGBM already handles NaN.
