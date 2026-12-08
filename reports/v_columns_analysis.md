# V-columns: missing structure and correlation

**Generated:** 2025-12-08

Total V columns: **339**

## Missing-pattern blocks

Agreement threshold: `0.99`. Blocks found: **9**.

| block | n_cols | mean_missing_rate | representative | members |
|---|---|---|---|---|
| 1 | 11 | 0.473 | V1 | ['V1', 'V2', 'V3', 'V4', 'V5']... |
| 2 | 23 | 0.129 | V12 | ['V12', 'V13', 'V14', 'V15', 'V16']... |
| 3 | 18 | 0.286 | V35 | ['V35', 'V36', 'V37', 'V38', 'V39']... |
| 4 | 22 | 0.131 | V53 | ['V53', 'V54', 'V55', 'V56', 'V57']... |
| 5 | 20 | 0.151 | V75 | ['V75', 'V76', 'V77', 'V78', 'V79']... |
| 6 | 86 | 0.001 | V279 | ['V95', 'V96', 'V97', 'V98', 'V99']... |
| 7 | 47 | 0.861 | V322 | ['V138', 'V139', 'V140', 'V141', 'V142']... |
| 8 | 66 | 0.763 | V220 | ['V167', 'V168', 'V169', 'V170', 'V171']... |
| 9 | 46 | 0.779 | V217 | ['V217', 'V218', 'V219', 'V223', 'V224']... |

## Correlation

Spearman, sample n=50000, |corr| distribution:

- |corr| >= 0.5: 4,723 pairs
- |corr| >= 0.7: 2,088 pairs
- |corr| >= 0.8: 1,547 pairs
- |corr| >= 0.9: 857 pairs
- |corr| >= 0.95: 432 pairs
- |corr| >= 0.99: 118 pairs

Correlation blocks (|corr| > 0.9): **139**.


## Recommendations

- Keep 9 V-column representatives (1 per missing-pattern block).
- Drop the other 330 V-columns as redundant (highly correlated within blocks).
- For each block, additionally keep `is_<block>_missing` flag if block-level missingness is predictive.
- Use `n_missing_V` as a row-level feature (from 03_eda_missing).
