"""Smoke-тесты для fraud.metrics

Проверяют корректность на маленьких синтетических примерах с известным
ответом. Интеграционные тесты (на реальном train) — в test_metrics_real.py
"""
import numpy as np
import pytest

from fraud.metrics import (
    alert_mask,
    alert_threshold,
    cost_at_alert_rate,
    evaluate_all,
    money_recall_at_alert_rate,
    pr_auc,
    precision_at_alert_rate,
    recall_at_alert_rate,
    roc_auc,
    savings_at_alert_rate,
)


class TestAlertMask:
    def test_exact_k(self):
        """alert_mask выбирает ровно k = int(alert_rate * N) транзакций"""
        scores = np.arange(100)  # 0..99
        mask = alert_mask(scores, alert_rate=0.1)
        assert mask.sum() == 10

    def test_picks_top(self):
        """Выбираются top-k по score, не bottom"""
        scores = np.array([0.1, 0.9, 0.5, 0.8, 0.3])
        mask = alert_mask(scores, alert_rate=0.4)  # k=2
        # top-2: индексы 1 (0.9) и 3 (0.8)
        assert list(np.where(mask)[0]) == [1, 3]

    def test_alert_rate_1(self):
        """alert_rate=1 -> все True"""
        scores = np.random.RandomState(0).rand(50)
        mask = alert_mask(scores, alert_rate=1.0)
        assert mask.all()

    def test_invalid_alert_rate(self):
        with pytest.raises(ValueError):
            alert_mask(np.arange(10), alert_rate=-0.1)
        with pytest.raises(ValueError):
            alert_mask(np.arange(10), alert_rate=1.5)


class TestRankingMetrics:
    def test_pr_auc_perfect(self):
        """Идеальное ранжирование -> PR-AUC = 1.0"""
        y_true = np.array([0, 0, 0, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.9, 0.95])
        assert pr_auc(y_true, y_score) == pytest.approx(1.0)

    def test_pr_auc_no_positives(self):
        """Нет положительных -> 0.0 (без падения)."""
        assert pr_auc(np.zeros(10), np.random.rand(10)) == 0.0

    def test_roc_auc_perfect(self):
        """Идеальное ранжирование -> ROC-AUC = 1.0."""
        y_true = np.array([0, 0, 0, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.9, 0.95])
        assert roc_auc(y_true, y_score) == pytest.approx(1.0)


class TestAtAlertRate:
    def test_precision_recall_at_alert_rate(self):
        """На синтетике: 10 алертов, из них 5 фрод -> precision=0.5"""
        y_true = np.array([1] * 5 + [0] * 5 + [0] * 90)
        y_score = np.concatenate([np.linspace(0.9, 0.5, 10), np.linspace(0.4, 0.0, 90)])
        # top-10 = первые 10, из них 5 фрод
        assert precision_at_alert_rate(y_true, y_score, 0.1) == pytest.approx(0.5)
        # recall = 5 из 5 = 1.0
        assert recall_at_alert_rate(y_true, y_score, 0.1) == pytest.approx(1.0)

    def test_money_recall(self):
        """Money recall взвешивает по сумме: ловим только крупный фрод"""
        y_true = np.array([1, 1, 0, 0])
        y_score = np.array([0.9, 0.1, 0.5, 0.2])  # алерт на индексе 0
        amount = np.array([1000.0, 10.0, 100.0, 100.0])
        # alert на индексе 0 (крупный фрод $1000)
        mr = money_recall_at_alert_rate(y_true, y_score, amount, 0.25)
        assert mr == pytest.approx(1000.0 / 1010.0)

    def test_money_recall_no_fraud_amount(self):
        """Нет фрода -> 0.0, без падения"""
        y_true = np.zeros(10)
        y_score = np.random.rand(10)
        amount = np.ones(10)
        assert money_recall_at_alert_rate(y_true, y_score, amount, 0.1) == 0.0


class TestCost:
    def test_cost_no_alert(self):
        """alert_rate -> 0: стоимость = сумма всего фрода (все FN)"""
        y_true = np.array([1, 1, 0])
        y_score = np.array([0.1, 0.2, 0.9])
        amount = np.array([100.0, 200.0, 50.0])
        # k=0 алертов -> все фроды FN -> cost = 300
        cost = cost_at_alert_rate(y_true, y_score, amount, 0.0, fp_cost=15)
        assert cost == pytest.approx(300.0)

    def test_cost_all_alert(self):
        """alert_rate=1: стоимость = fp_cost * n_normal"""
        y_true = np.array([1, 1, 0, 0, 0])
        y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        amount = np.array([100.0, 200.0, 50.0, 60.0, 70.0])
        cost = cost_at_alert_rate(y_true, y_score, amount, 1.0, fp_cost=15)
        # все фроды пойманы (FN=0), 3 ложные тревоги * 15 = 45
        assert cost == pytest.approx(45.0)

    def test_savings_equals_baseline_minus_cost(self):
        """savings = total_fraud_amount - cost."""
        y_true = np.array([1, 1, 0, 0])
        y_score = np.array([0.9, 0.1, 0.5, 0.2])
        amount = np.array([100.0, 200.0, 50.0, 60.0])
        cost = cost_at_alert_rate(y_true, y_score, amount, 0.25, fp_cost=15)
        savings = savings_at_alert_rate(y_true, y_score, amount, 0.25, fp_cost=15)
        assert savings == pytest.approx(300.0 - cost)


class TestEvaluateAll:
    def test_keys_present(self):
        """evaluate_all возвращает все ожидаемые ключи."""
        y_true = np.array([0, 1, 0, 1, 0, 0, 1, 0, 0, 0])
        y_score = np.array([0.1, 0.9, 0.2, 0.7, 0.3, 0.4, 0.85, 0.15, 0.25, 0.05])
        amount = np.arange(1, 11, dtype=float) * 10
        result = evaluate_all(y_true, y_score, amount, alert_rate=0.3, fp_cost=15)
        expected_keys = {
            "alert_rate", "threshold", "n", "n_alerts", "n_fraud",
            "total_fraud_amount", "pr_auc", "roc_auc", "precision",
            "recall", "money_recall", "expected_cost", "savings", "savings_pct",
        }
        assert set(result.keys()) == expected_keys

    def test_types_serializable(self):
        """Все значения — Python-типы (float/int), не numpy."""
        y_true = np.array([0, 1, 0, 1])
        y_score = np.array([0.1, 0.9, 0.2, 0.7])
        amount = np.array([10.0, 20.0, 30.0, 40.0])
        result = evaluate_all(y_true, y_score, amount, alert_rate=0.25, fp_cost=15)
        for k, v in result.items():
            assert isinstance(v, (int, float)), f"{k} is {type(v)}"

class TestHandCalculated:
    """Один пример, посчитанный вручную. Сверяет формулы с ожидаемым ответом

    Пример: N=10, 4 фрода (idx 1, 3, 5, 8), alert_rate=0.3 (k=3)
    Детали — в notebooks/07_metrics_manual_check.ipynb
    """
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
    y_score = np.array([0.9, 0.85, 0.7, 0.65, 0.6, 0.55, 0.5, 0.4, 0.3, 0.2])
    amount = np.array([10, 100, 20, 200, 30, 300, 40, 50, 400, 60], dtype=float)
    alert_rate = 0.3
    fp_cost = 15.0

    def test_alert_mask_top3(self):
        """top-3 по score = idx 0, 1, 2"""
        mask = alert_mask(self.y_score, self.alert_rate)
        assert list(np.where(mask)[0]) == [0, 1, 2]

    def test_precision_hand(self):
        """TP=1 (idx1), алертов=3 -> precision = 1/3"""
        assert precision_at_alert_rate(self.y_true, self.y_score, self.alert_rate) == pytest.approx(1 / 3)

    def test_recall_hand(self):
        """Поймали 1 из 4 фродов -> 1/4"""
        assert recall_at_alert_rate(self.y_true, self.y_score, self.alert_rate) == pytest.approx(1 / 4)

    def test_money_recall_hand(self):
        """Пойманные деньги $100 из $1000 -> 0.1"""
        assert money_recall_at_alert_rate(self.y_true, self.y_score, self.amount, self.alert_rate) == pytest.approx(0.1)

    def test_cost_hand(self):
        """FN=900 (idx3+idx5+idx8), FP=2x15=30 -> cost=930"""
        assert cost_at_alert_rate(self.y_true, self.y_score, self.amount, self.alert_rate, self.fp_cost) == pytest.approx(930.0)

    def test_savings_hand(self):
        """1000 - 930 = 70"""
        assert savings_at_alert_rate(self.y_true, self.y_score, self.amount, self.alert_rate, self.fp_cost) == pytest.approx(70.0)

    def test_threshold_hand(self):
        """k=3, threshold = 0.7"""
        assert alert_threshold(self.y_score, self.alert_rate) == pytest.approx(0.70)

    def test_pr_auc_hand(self):
        """AP = 1/8 + 1/8 + 1/8 + 1/9 = 35/72"""
        assert pr_auc(self.y_true, self.y_score) == pytest.approx(35 / 72, abs=1e-6)

    def test_roc_auc_hand(self):
        """13 concordant pairs / (4x6) = 13/24"""
        assert roc_auc(self.y_true, self.y_score) == pytest.approx(13 / 24)