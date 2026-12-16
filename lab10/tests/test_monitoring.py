"""Drift statistics and retraining policy."""
import numpy as np

from lab10.app.preprocess import load_config
from lab10.monitoring.drift import check, psi
from lab10.monitoring.policy import should_retrain

CFG = load_config()
rng = np.random.default_rng(42)
REF = rng.normal(0, 1, 5000)


def test_no_drift_on_same_distribution():
    res = check(REF, rng.normal(0, 1, 200), CFG)
    assert res["psi"] < 0.2 and res["ks_p"] > 0.01 and not res["alert"]


def test_alert_on_shifted_distribution():
    res = check(REF, rng.normal(1.0, 1, 200), CFG)
    assert res["alert"] and res["ks_p"] < 0.01 and res["psi"] > 0.2


def test_psi_is_zero_for_identical():
    assert psi(REF, REF) < 1e-6


def test_policy_three_consecutive_days():
    assert should_retrain([True, True, True])[0]
    assert not should_retrain([True, True, False, True, True])[0]


def test_policy_accuracy_drop():
    assert should_retrain([], current_acc=0.86, baseline_acc=0.917)[0]       # 5.7 points
    assert not should_retrain([], current_acc=0.88, baseline_acc=0.917)[0]   # 3.7 points
