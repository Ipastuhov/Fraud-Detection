# What we learned: EDA summary

Сжатая сводка находок фазы EDA (notebooks 01-05). Служит входом в feature engineering
и контекстом для возврата к проекту через время.

## Данные и качество

- **Shape:** 590,540 x 434 (после merge transaction + identity).
- **Memory:** 924 MB (после reduce_mem_usage, 53% reduction от 1984 MB).
- **Дубли:** 0 полных дублей строк, 0 дублей TransactionID.
- **Константные колонки:** 0.
- **Пропуски:** 0 колонок со 100% NaN, 74 колонки с >80% NaN, 112 колонок с <5% NaN.
- **isFraud:** 3.4990% (20,663 из 590,540). Дисбаланс подтверждён.

## Время

- **TransactionDT:** offset от base_date = 2017-11-30 (assumption A1).
  Диапазон: 86,400 - 15,811,131 (~182 дня, 2017-12-01 .. 2018-05-31).
- **Отсортирован по времени:** True. Time-based split возможен.
- **Split 60/20/20:** train ~354,324 / val ~118,108 / test ~118,108.
  Fraud_rate в каждой части: ~3.5% (проверено в fraud_dynamics).
- **Час/день недели:** в EDA chi-square показал [значимую/незначимую] связь
  с isFraud. [Фактические цифры — см. reports/time_features_analysis.md].

## Сумма и десятичная часть

- **TransactionAmt:** min $0.25, max $31,937, mean $135, median $68, std $239.
  Сильный правый скос. Log1p-трансформация нужна.
- **Фрод vs норма:** mean fraud $[X] vs mean normal $[Y]; median fraud $[X] vs
  normal $[Y]. Фрод в среднем [дороже/дешевле/равен].
- **Десятичная часть:** [доля круглых сумм] - cents == 0; доля .99 - [X]%.
  Fraud_rate по центам: [разброс X-XX%] или [ровный ~3.5%].

## Категориальные признаки

- **ProductCD:** 5 категорий. Fraud_rate: [min-max]. [W/C выше среднего / без разницы].
- **card4:** 4-5 категорий. Fraud_rate: [min-max]. [Разница X п.п.].
- **card6:** 2-3 категории. Fraud_rate: credit [X]% vs debit [Y]%.
- **DeviceType:** desktop / mobile / MISSING (76%). Fraud_rate MISSING [X]%
  vs desktop [Y]% vs mobile [Z]%. [MISSING - сигнал / не сигнал].
- **P_emaildomain:** ~60 категорий. Fraud_rate: [min-max] для n>=100.
  Редкие домены (n<100): [агрегатный fraud_rate] vs частые [Y]%. [Сигнал есть / нет].

## Пропуски как сигнал

- **n_missing_total:** монотонно связан с fraud_rate. Дециль с максимумом пропусков:
  fraud_rate [X]% vs overall 3.5%. Сильная фича.
- **Группы V, id, D, M:** в V и id — [N] колонок с delta > 0.5 п.п.
  (fraud_rate при пропуске vs при наличии). [MISSING = сигнал].
- **n_missing_V:** бимодально (0 или 339). Указывает на "Vesta engine" блоки.

## V-колонки

- **339 V-колонок** (78% датасета). Формируют ~[N] блоков по паттерну пропусков
  (agreement > 0.99). Внутри блоков |Spearman| > 0.9.
- **Reduction:** 339 -> ~[N] представителей (1 на блок).
- **Политика:** 1 представитель + n_missing_V + is_<block>_missing.
  См. docs/feature_policy.md.

## Кардинальность

- **Low (<=10):** ProductCD, card4, card6, M1-M9, DeviceType. One-hot безопасен.
- **Medium (11-50):** большинство id_*. Category dtype.
- **High (51-500):** P_emaildomain, R_emaildomain, card2, addr1. Target encoding.
- **Very high (>500):** DeviceInfo, card1. Frequency encoding / binning.
- **Редкие (<100):** [N] колонок с длинным хвостом. [Rare signal есть / нет].

## Что мы НЕ знаем (открытые вопросы)

- **V-колонки семантика:** Vesta не раскрыла. Гипотеза H8 (блоки как сигнал) -
  единственное, что мы можем проверить.
- **Взаимодействия:** кросс-таблицы проверены только для ProductCD x card6.
  Остальные (hour x ProductCD, card1 x email) - для feature engineering.
- **Концепт-дрифт:** fraud_rate может меняться во времени (видели в fraud_dynamics).
  В этой итерации не моделируем.
- **Стоимость ошибок:** cost.false_alarm = $15 - оценка. Может уточняться.

## Что мы ожидаем увидеть в feature engineering

- **P0-фичи:** log_amt, hour, day_of_week, has_identity, D1, n_missing_V,
  is_<block>_missing, ProductCD (category), P_emaildomain (target encoded).
- **P1-фичи:** is_round, card6 x ProductCD, card1 (frequency), D4/D10/D15.
- **P2-фичи:** is_99, amt_cents (category), DeviceInfo binning.

См. docs/hypotheses.md для полного списка и приоритетов.

## Связанные документы

- docs/problem_statement.md, decisions.md, feature_policy.md,
  assumptions_and_risks.md, data_dictionary.md
- reports/*.md (детали EDA)
- notebooks/01_load_and_check.ipynb .. 05_eda_v_columns.ipynb