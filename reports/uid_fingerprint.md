# Client fingerprint (uid) analysis

**Generated:** 2025-12-08

**uid cols:** `card1, card2, card3, card4, card5, card6, addr1, day_first`

## D1 semantics

Checked on top-3 card1 (see notebook cell 3). D1 monotonic? verdict отражён в выводе ячейки 3.

## Group size distribution

- total rows: 590,540
- unique uids: 222,493
- mean size: 2.65
- median size: 1
- max size: 1,414
- coverage (size >= 2): 78.16%

## Fraud rate by uid group size

| group_size   |      n |   n_fraud |   fraud_rate |
|:-------------|-------:|----------:|-------------:|
| 1            | 128982 |      3077 |    0.023856  |
| 2            |  73866 |      2259 |    0.0305824 |
| 3-5          | 126149 |      4256 |    0.0337379 |
| 6-20         | 191547 |      7418 |    0.0387268 |
| 21-100       |  64855 |      3498 |    0.0539357 |
| >100         |   5141 |       155 |    0.0301498 |

## Group purity (size >= 5)

- pure fraud: 518 (1.77%)
- pure normal: 26,755 (91.58%)
- mixed: 1,941 (6.64%)

## Comparison with naive uid (no day_first)

|        |   with_day_first |   without |
|:-------|-----------------:|----------:|
| 1      |        0.023856  | 0.0329531 |
| 2      |        0.0305824 | 0.0311381 |
| 3-5    |        0.0337379 | 0.0299175 |
| 6-20   |        0.0387268 | 0.028013  |
| 21-100 |        0.0539357 | 0.0287982 |
| >100   |        0.0301498 | 0.0404391 |