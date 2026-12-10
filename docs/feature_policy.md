# Feature Policy — разрешённые и запрещённые признаки

Правило: **каждый признак сверяется с этим списком** перед использованием в модели.
Если признака нет в списке — **сначала** добавить, **потом** строить.
Граница знания: `t = TransactionDT` (момент авторизации), см. `problem_statement.md` §4.

## Легенда

| Маркер | Значение |
|---|---|
| [Разрешено] | Доступен в момент `t` |
| [Запрещено] | Данные из будущего или target |
| [Пограничный] | Разрешён только при условии (time-aware, OOF, train-only) |

## Разрешённые признаки

| Группа | Признаки | Обоснование |
|---|---|---|
| ID | `TransactionID` | Идентификатор, известен. Предиктивной силы нет, нужен для join |
| Время | `TransactionDT` | Текущее время транзакции |
| Сумма | `TransactionAmt` | Сумма текущей транзакции |
| Продукт | `ProductCD` | Код продукта |
| Карта | `card1`–`card6` | Атрибуты карты (тип, банк, страна) |
| Адрес | `addr1`, `addr2` | Адрес покупателя |
| Расстояние | `dist1`, `dist2` | Расстояние между адресами |
| Email | `P_emaildomain`, `R_emaildomain` | Домены email |
| Счётчики | `C1`–`C14` | Исторические счётчики Vesta, обновляются до `t` |
| Тайм-дельты | `D1`–`D15` | Время с предыдущей транзакции, известно до `t` |
| Match | `M1`–`M9` | Совпадение email/адрес/телефон, проверяется при авторизации |
| Vesta | `V1`–`V339` | Проприетарные features, доступны в реальном времени |
| Device | `DeviceType`, `DeviceInfo` | Тип/инфо устройства (покрытие ~24%) |
| Identity | `id_12`–`id_38` | Анонимизированные признаки (покрытие ~24%) |

Производные признаки (разрешены):

| Признак | Как строится | Почему разрешён |
|---|---|---|
| `hour` из `TransactionDT` | `pd.to_datetime(..., unit="s", origin=base).dt.hour` | Использует только текущее время |
| `day_of_week` из `TransactionDT` | То же | То же |
| `log_amt = log1p(TransactionAmt)` | `np.log1p` | Монотонное преобразование текущей суммы |
| `is_night` = hour ∈ [0, 5] | Бинарный флаг | Из текущего времени |
| `has_identity` = `DeviceType.notna()` | Флаг | Из текущей транзакции |

## Запрещённые признаки

| Признак | Почему запрещён |
|---|---|
| `isFraud` | Target, прямая утечка |
| Будущие транзакции карты: «средняя сумма следующих N транзакций» | На `t` их ещё нет |
| Результат chargeback | Придёт через недели |
| Долгосрочные агрегаты «за 30 дней» | На `t` окно не закрыто |
| Результаты ручной проверки | На `t` не проведены |
| `mean(TransactionAmt)` по всему датасету | Включает строки после `t` |
| `std`, `quantiles` по всей таблице | Подглядывание в будущее |
| Target encoding на всём train без OOF | Утечка через fold |

Правило: если фича использует строки после `t` или `isFraud` — она запрещена в текущем виде.

## Пограничные признаки (разрешены при условии)

| Признак | Условие разрешения |
|---|---|
| Агрегаты по train-периоду (`mean`, `std`, `count` по `card1`) | Считать только по строкам с `TransactionDT < t` (rolling/expanding) |
| Target encoding (`mean(isFraud)` по `card1`) | Time-aware или out-of-fold на train. Не на всём train сразу |
| Агрегаты по `card1`/`addr1` | Только по историческим транзакциям до `t` |
| `StandardScaler`, `MinMaxScaler` | `fit` только на train, `transform` на val/test |
| `pd.Categorical` для val/test | Категории фиксируются на train, не пересчитываются |
| Среднее по train (для нормализации) | Только на train-сплите, после split, не на всех данных |

Тест для пограничного: «Использует ли эта фича будущие строки или target?»
Если да — она фактически запрещённая в текущем виде. Разрешить можно только после
переделки (time-aware, OOF, train-only).

## Как проверять новый признак

Перед добавлением фичи в модель ответить на 3 вопроса:

1. Если транзакция `t` произошла сейчас, знаю ли я это значение прямо сейчас?
   - Да -> [Разрешено].
   - Нет -> [Запрещено].
   - Зависит -> [Пограничный], определить условие.

2. Какие строки использует расчёт?
   - Только текущую -> [Разрешено].
   - Строки с `TransactionDT < t` -> [Разрешено] (time-aware).
   - Строки с `TransactionDT > t` -> [Запрещено].
   - Весь датасет -> [Запрещено] (если не train-only).

3. Использует ли фича `isFraud`?
   - Нет -> [Разрешено].
   - Да, но OOF/time-aware -> [Пограничный] (при условии).
   - Да, напрямую -> [Запрещено].

## Categorical encoding policy (based on `reports/cardinality_analysis.md`)

| Cardinality | Columns | Strategy |
|---|---|---|
| Low (<=10) | ProductCD, card4, card6, M1-M9, DeviceType | One-hot OR `category` dtype (natively) |
| Medium (11-50) | most id_* | `category` dtype; target encoding with CV if needed |
| High (51-500) | P_emaildomain, R_emaildomain, card2-card3, addr1 | Target encoding with smoothing (out-of-fold), OR `category` for CatBoost |
| Very high (>500) | DeviceInfo, card1, id_30 | Frequency encoding; consider dropping or binning |

**Rare values (< 100 rows):**
- If delta vs common categories is < 0.5pp in absolute value -> collapse to `OTHER` before split.
- If delta is significant -> keep rare values (target encoding handles them) or use CatBoost native handling.
- Collapsing must be done on train only, categories fixed, applied to val/test (see cross-split rule).

## V-columns policy (based on reports/v_columns_analysis.md)

V columns (`V1`-`V339`) form ~5-15 "blocks" (Vesta engines). Within a block:
- columns share missing pattern (agreement > 0.99)
- columns are highly correlated (|Spearman| > 0.9)

Policy:
- Keep **1 representative per block** (lowest missing_rate).
- Drop other columns in the block (redundant).
- Additionally keep `is_<block>_missing` flag if block missingness is predictive.
- Use `n_missing_V` as row-level feature.

This reduces 339 V columns to ~5-15 useful features + block-level flags.

## Связанные документы

- `docs/problem_statement.md` §4 — граница знания (концептуально).
- `docs/decisions.md` — схема split (time-based 60/20/20) и защита от temporal leakage.
- `docs/data_dictionary.md` — описание групп признаков

## Missing values policy

- **LightGBM / CatBoost:** NaN остаются как есть. Импутация (медиана/мода)
  уничтожает сигнал «пропуск». NaN — это информация, не дефект.
- **Линейные модели (LR, LogReg):** `SimpleImputer(strategy="median")` в Pipeline.
  Деревья — без импутации; линейные — с.
- **Дополнительные признаки:** `n_missing_<group>` (V, id, D, M, C) и
  `n_missing_total` — row-wise агрегаты по текущей строке. Разрешены
  (feature_policy.md, «производные»).
- **Не использовать:** заполнение NaN «средним по всей таблице train+val» —
  leakage. Если заполнять, то `fit` только на train.