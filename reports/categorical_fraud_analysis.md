# Categorical features — fraud analysis

**Generated:** 2026-12-08 01:37

Overall fraud rate: **3.4990%**

## ProductCD

| category | n | share | fraud_rate | money_share | reliable |
|---|---|---|---|---|---|
| C | 68,519 | 11.60% | 11.6873% | 13.3247% | True |
| S | 11,628 | 1.97% | 5.8996% | 6.1951% | True |
| H | 33,024 | 5.59% | 4.7662% | 10.2067% | True |
| R | 37,699 | 6.38% | 3.7826% | 5.4854% | True |
| W | 439,670 | 74.45% | 2.0399% | 3.0507% | True |

## card4

| category | n | share | fraud_rate | money_share | reliable |
|---|---|---|---|---|---|
| discover | 6,651 | 1.13% | 7.7282% | 10.2970% | True |
| visa | 384,767 | 65.16% | 3.4756% | 3.8990% | True |
| mastercard | 189,217 | 32.04% | 3.4331% | 3.4161% | True |
| american express | 8,328 | 1.41% | 2.8698% | 2.9696% | True |
| MISSING | 1,577 | 0.27% | 2.5999% | 2.2961% | True |

## card6

| category | n | share | fraud_rate | money_share | reliable |
|---|---|---|---|---|---|
| credit | 148,986 | 25.23% | 6.6785% | 5.8517% | True |
| MISSING | 1,571 | 0.27% | 2.4825% | 2.0763% | True |
| debit | 439,938 | 74.50% | 2.4263% | 2.7786% | True |
| charge card | 15 | 0.00% | 0.0000% | 0.0000% | False |
| debit or credit | 30 | 0.01% | 0.0000% | 0.0000% | False |

## DeviceType (MISSING = NaN)

| category | n | share | fraud_rate | money_share | reliable |
|---|---|---|---|---|---|
| mobile | 55,645 | 9.42% | 10.1662% | 14.1284% | True |
| desktop | 85,165 | 14.42% | 6.5215% | 5.7046% | True |
| MISSING | 449,730 | 76.16% | 2.1017% | 3.0706% | True |

## P_emaildomain (top-15 by fraud_rate, n>=100)

| category | n | share | fraud_rate | money_share | reliable |
|---|---|---|---|---|---|
| mail.com | 559 | 0.09% | 18.9624% | 37.4328% | True |
| outlook.es | 438 | 0.07% | 13.0137% | 15.2547% | True |
| aim.com | 315 | 0.05% | 12.6984% | 9.9412% | True |
| outlook.com | 5,096 | 0.86% | 9.4584% | 7.0824% | True |
| hotmail.es | 305 | 0.05% | 6.5574% | 6.6767% | True |
| live.com.mx | 749 | 0.13% | 5.4740% | 8.1887% | True |
| hotmail.com | 45,250 | 7.66% | 5.2950% | 3.6394% | True |
| gmail.com | 228,355 | 38.67% | 4.3542% | 4.7520% | True |
| yahoo.fr | 143 | 0.02% | 3.4965% | 3.6857% | True |
| embarqmail.com | 260 | 0.04% | 3.4615% | 4.0322% | True |
| mac.com | 436 | 0.07% | 3.2110% | 3.5631% | True |
| icloud.com | 6,267 | 1.06% | 3.1434% | 2.5211% | True |
| comcast.net | 7,888 | 1.34% | 3.1187% | 8.0096% | True |
| charter.net | 816 | 0.14% | 3.0637% | 9.1897% | True |
| MISSING | 94,456 | 15.99% | 2.9538% | 3.8064% | True |

