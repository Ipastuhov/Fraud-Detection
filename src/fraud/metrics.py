"""Метрики для fraud detection.

Все метрики считаются в терминах `alert_rate` (доля алертов), а не абсолютного
порога: `alert_rate` — это бизнес-параметр (бюджет ручной проверки,
см. `configs/config.yaml` -> `alert_rate = 0.01`). Порог подбирается так, чтобы
ровно `alert_rate * N` транзакций с наибольшим `P(fraud)` попадали в алерты

Метрики:
- `pr_auc`: качество ранжирования при сильном дисбалансе (PRIMARY)
- `roc_auc`: для сравнения с публичными бенчмарками (SECONDARY)
- `precision_at_alert_rate`: КПД аналитика — доля реального фрода среди алертов
- `recall_at_alert_rate`: доля пойманного фрода по количеству
- `money_recall_at_alert_rate`: доля пойманного фрода по деньгам (CRITICAL,
  см. `docs/decisions.md`)
- `cost_at_alert_rate`: ожидаемая стоимость (FN = `TransactionAmt`,
  FP = `cost.false_alarm` из конфига)
- `savings_at_alert_rate`: экономия относительно "ничего не проверять"
- `evaluate_all`: оркестратор, возвращает dict со всеми метриками

Все функции принимают `array-like` и возвращают Python-числа (`float`, `int`),
чтобы результат был сериализуемым в JSON/markdown без зависимостей от numpy
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, roc_auc_score


# ---------- Внутренние хелперы ----------


def _to_arrays(
    y_true: ArrayLike,
    y_score: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true)
    ys = np.asarray(y_score)
    if yt.shape != ys.shape:
        raise ValueError(f"shape mismatch: y_true={yt.shape}, y_score={ys.shape}")
    if yt.ndim != 1:
        raise ValueError(f"expected 1-D arrays, got ndim={yt.ndim}")
    return yt, ys


def _validate_alert_rate(alert_rate: float) -> None:
    """alert_rate должен быть в [0, 1].

    0 — легитимный edge case: "ничего не проверять" (baseline для cost/savings).
    1 — "проверять всё".
    """
    if not (0.0 <= alert_rate <= 1.0):
        raise ValueError(f"alert_rate must be in [0, 1], got {alert_rate}")


def alert_mask(y_score: ArrayLike, alert_rate: float) -> np.ndarray:
    """Булев массив: True для top-k транзакций по y_score, k = int(alert_rate * N)

    Используется стабильная сортировка (mergesort): при равных score
    выбирается меньший индекс — детерминированный результат при одинаковых входах

    Параметры
    ----------
    y_score : array-like
        Предсказанные вероятности фрода, shape (N,)
    alert_rate : float
        Доля алертов, (0, 1]

    Возвращает
    ----------
    np.ndarray
        Булев массив shape (N,), True = транзакция попала в алерты
    """
    _validate_alert_rate(alert_rate)
    scores = np.asarray(y_score)
    n = scores.size
    k = int(alert_rate * n)

    if k <= 0:
        return np.zeros(n, dtype=bool)
    if k >= n:
        return np.ones(n, dtype=bool)

    order = np.argsort(-scores, kind="mergesort")
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def alert_threshold(y_score: ArrayLike, alert_rate: float) -> float:
    """Порог для деплоя: y_score >= threshold даёт ~alert_rate * N алертов

    В отличие от `alert_mask`, использует `>=`, поэтому при ties на границе
    может дать чуть больше `alert_rate * N` алертов. Для оценки метрик
    используйте `alert_mask` (точное k), для деплоя — эту функцию

    Параметры
    ----------
    y_score : array-like
        Предсказанные вероятности, shape (N,)
    alert_rate : float
        Доля алертов, (0, 1]

    Возвращает
    ----------
    float
        Порог; при alert_rate=1 возвращает -inf, при alert_rate -> 0 — +inf
    """
    _validate_alert_rate(alert_rate)
    scores = np.asarray(y_score)
    n = scores.size
    k = int(alert_rate * n)
    if k <= 0:
        return float("inf")
    if k >= n:
        return float("-inf")
    return float(np.partition(scores, n - k)[n - k])


# ---------- Primary / secondary: ранжирование ----------


def pr_auc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """PR-AUC (average precision) — площадь под кривой precision-recall

    При сильном дисбалансе классов (fraud_rate ~3.5%) — более честная метрика,
    чем ROC-AUC. Random baseline: PR-AUC = fraud_rate (не 0.5!)

    Параметры
    ----------
    y_true : array-like
        Бинарные метки (0/1), shape (N,)
    y_score : array-like
        Предсказанные вероятности, shape (N,)

    Возвращает
    ----------
    float
        PR-AUC в [0, 1]. Если в y_true нет положительных, возвращает 0.0
    """
    yt, ys = _to_arrays(y_true, y_score)
    if yt.sum() == 0:
        return 0.0
    if yt.sum() == yt.size:
        return 1.0
    return float(average_precision_score(yt, ys))


def roc_auc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """ROC-AUC — площадь под ROC-кривой

    Secondary-метрика: для сравнения с публичными бенчмарками Kaggle

    Параметры
    ----------
    y_true : array-like
        Бинарные метки (0/1), shape (N,)
    y_score : array-like
        Предсказанные вероятности, shape (N,)

    Возвращает
    ----------
    float
        ROC-AUC в [0, 1]. Если в y_true только один класс, возвращает 0.5
    """
    yt, ys = _to_arrays(y_true, y_score)
    if yt.sum() == 0 or yt.sum() == yt.size:
        return 0.5
    return float(roc_auc_score(yt, ys))


# ---------- Метрики при заданном alert_rate ----------


def precision_at_alert_rate(
    y_true: ArrayLike,
    y_score: ArrayLike,
    alert_rate: float,
) -> float:
    """Precision @ alert_rate: доля реального фрода среди алертов

    КПД аналитика: из `alert_rate * N` проверок — сколько реально фрод

    Параметры
    ----------
    y_true : array-like
        Бинарные метки (0/1), shape (N,)
    y_score : array-like
        Предсказанные вероятности, shape (N,)
    alert_rate : float
        Доля алертов, (0, 1]

    Возвращает
    ----------
    float
        Precision в [0, 1]. При 0 алертов — 0.0
    """
    yt, ys = _to_arrays(y_true, y_score)
    mask = alert_mask(ys, alert_rate)
    n_alerts = int(mask.sum())
    if n_alerts == 0:
        return 0.0
    return float(yt[mask].sum() / n_alerts)


def recall_at_alert_rate(
    y_true: ArrayLike,
    y_score: ArrayLike,
    alert_rate: float,
) -> float:
    """Recall @ alert_rate: доля пойманного фрода по количеству

    При alert_rate=1% и fraud_rate=3.5% математический максимум — ~28.6%
    (10 из 35 алертов на 1000 транзакций). Реалистично 15-25%

    Параметры
    ----------
    y_true : array-like
        Бинарные метки (0/1), shape (N,)
    y_score : array-like
        Предсказанные вероятности, shape (N,)
    alert_rate : float
        Доля алертов, (0, 1]

    Возвращает
    ----------
    float
        Recall в [0, 1]. Если в y_true нет фрода, возвращает 0.0
    """
    yt, ys = _to_arrays(y_true, y_score)
    n_fraud = int(yt.sum())
    if n_fraud == 0:
        return 0.0
    mask = alert_mask(ys, alert_rate)
    return float((yt & mask).sum() / n_fraud)


def money_recall_at_alert_rate(
    y_true: ArrayLike,
    y_score: ArrayLike,
    amount: ArrayLike,
    alert_rate: float,
) -> float:
    """Money recall @ alert_rate: доля пойманного фрода по деньгам

    Взвешивает пойманный фрод по `TransactionAmt`: ловля крупных фродов важнее
    ловли мелких. Критичная метрика для бизнеса (см. `docs/decisions.md`)

    Параметры
    ----------
    y_true : array-like
        Бинарные метки (0/1), shape (N,)
    y_score : array-like
        Предсказанные вероятности, shape (N,)
    amount : array-like
        Суммы транзакций (`TransactionAmt`), shape (N,)
    alert_rate : float
        Доля алертов, (0, 1]

    Возвращает
    ----------
    float
        Доля пойманных денег в [0, 1]. Если суммарная сумма фрода = 0,
        возвращает 0.0
    """
    yt, ys = _to_arrays(y_true, y_score)
    amt = np.asarray(amount)
    if amt.shape != yt.shape:
        raise ValueError(f"amount shape {amt.shape} != y_true shape {yt.shape}")

    total_fraud_amt = amt[yt == 1].sum()
    if total_fraud_amt == 0:
        return 0.0

    mask = alert_mask(ys, alert_rate)
    caught_mask = mask & (yt == 1)
    return float(amt[caught_mask].sum() / total_fraud_amt)


# ---------- Стоимость и экономия ----------


def cost_at_alert_rate(
    y_true: ArrayLike,
    y_score: ArrayLike,
    amount: ArrayLike,
    alert_rate: float,
    fp_cost: float,
) -> float:
    """Ожидаемая стоимость при заданном alert_rate

    Стоимость = FN_cost + FP_cost:
    - FN (пропущенный фрод): стоимость = `TransactionAmt` транзакции
    - FP (ложная тревога): стоимость = `fp_cost` за каждую (константа)

    Параметры
    ----------
    y_true : array-like
        Бинарные метки (0/1), shape (N,)
    y_score : array-like
        Предсказанные вероятности, shape (N,)
    amount : array-like
        Суммы транзакций, shape (N,)
    alert_rate : float
        Доля алертов, (0, 1]
    fp_cost : float
        Стоимость одной ложной тревоги (в тех же единицах, что и `amount`)

    Возвращает
    ----------
    float
        Суммарная ожидаемая стоимость (в единицах `amount`)
    """
    yt, ys = _to_arrays(y_true, y_score)
    amt = np.asarray(amount)
    if amt.shape != yt.shape:
        raise ValueError(f"amount shape {amt.shape} != y_true shape {yt.shape}")
    if fp_cost < 0:
        raise ValueError(f"fp_cost must be >= 0, got {fp_cost}")

    mask = alert_mask(ys, alert_rate)
    fn_mask = (~mask) & (yt == 1)
    fp_mask = mask & (yt == 0)

    fn_cost = float(amt[fn_mask].sum())
    fp_total_cost = float(fp_cost * fp_mask.sum())
    return fn_cost + fp_total_cost


def savings_at_alert_rate(
    y_true: ArrayLike,
    y_score: ArrayLike,
    amount: ArrayLike,
    alert_rate: float,
    fp_cost: float,
) -> float:
    """Экономия относительно baseline "ничего не проверять"

    Baseline: все транзакции пропускаются, потери = сумма всего фрода
    Экономия = `fraud_amount_total - cost_at_alert_rate(...)`

    Может быть отрицательной: если FP-стоимость превышает пойманные деньги,
    модель убыточна при данном alert_rate

    Параметры
    ----------
    См. `cost_at_alert_rate`

    Возвращает
    ----------
    float
        Экономия в единицах `amount`. > 0 — модель выгодна, < 0 — убыточна
    """
    yt, ys = _to_arrays(y_true, y_score)
    amt = np.asarray(amount)
    if amt.shape != yt.shape:
        raise ValueError(f"amount shape {amt.shape} != y_true shape {yt.shape}")

    total_fraud_amt = float(amt[yt == 1].sum())
    cost = cost_at_alert_rate(yt, ys, amt, alert_rate, fp_cost)
    return total_fraud_amt - cost


# ---------- Оркестратор ----------


def evaluate_all(
    y_true: ArrayLike,
    y_score: ArrayLike,
    amount: ArrayLike,
    alert_rate: float,
    fp_cost: float,
) -> dict[str, Any]:
    """Считает все метрики сразу

    Параметры
    ----------
    y_true : array-like
        Бинарные метки (0/1), shape (N,)
    y_score : array-like
        Предсказанные вероятности, shape (N,)
    amount : array-like
        Суммы транзакций (`TransactionAmt`), shape (N,)
    alert_rate : float
        Доля алертов, (0, 1]
    fp_cost : float
        Стоимость одной ложной тревоги (см. `configs/config.yaml` ->
        `cost.false_alarm = 15`)

    Возвращает
    ----------
    dict[str, Any]
        Все метрики: alert_rate, threshold, n, n_alerts, n_fraud,
        total_fraud_amount, pr_auc, roc_auc, precision, recall,
        money_recall, expected_cost, savings, savings_pct
    """
    yt, ys = _to_arrays(y_true, y_score)
    amt = np.asarray(amount)
    if amt.shape != yt.shape:
        raise ValueError(f"amount shape {amt.shape} != y_true shape {yt.shape}")

    n = yt.size
    n_alerts = int(alert_mask(ys, alert_rate).sum())
    total_fraud_amt = float(amt[yt == 1].sum())
    cost = cost_at_alert_rate(yt, ys, amt, alert_rate, fp_cost)
    savings = total_fraud_amt - cost

    return {
        "alert_rate": float(alert_rate),
        "threshold": alert_threshold(ys, alert_rate),
        "n": int(n),
        "n_alerts": n_alerts,
        "n_fraud": int(yt.sum()),
        "total_fraud_amount": total_fraud_amt,
        "pr_auc": pr_auc(yt, ys),
        "roc_auc": roc_auc(yt, ys),
        "precision": precision_at_alert_rate(yt, ys, alert_rate),
        "recall": recall_at_alert_rate(yt, ys, alert_rate),
        "money_recall": money_recall_at_alert_rate(yt, ys, amt, alert_rate),
        "expected_cost": cost,
        "savings": savings,
        "savings_pct": (savings / total_fraud_amt) if total_fraud_amt > 0 else 0.0,
    }