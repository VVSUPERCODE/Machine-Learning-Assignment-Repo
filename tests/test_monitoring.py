import numpy as np
import pandas as pd

from config import config as C
from serving.monitoring import (RequestMonitor, compute_drift, psi_categorical, psi_level, psi_numeric,
                                simulate_drift)


def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi_numeric(a, a) < 1e-6
    assert psi_numeric(a, pd.Series(rng.normal(2, 1, 5000))) > 0.2


def test_psi_categorical_and_levels():
    ref = pd.Series(["a"] * 80 + ["b"] * 20)
    assert psi_categorical(ref, ref) < 1e-6
    assert psi_categorical(ref, pd.Series(["a"] * 20 + ["b"] * 60 + ["c"] * 20)) > 0.2
    assert [psi_level(v) for v in (0.05, 0.15, 0.5)] == ["low", "moderate", "significant"]


def test_no_drift_on_holdout_and_alert_on_simulated_drift(test_df):
    ref = pd.read_csv(C.DATA_REFERENCE / "reference.csv")
    cur = test_df[C.FEATURES]
    ok = compute_drift(ref, cur)
    assert ok["overall_status"] == "low" and not ok["alert"]
    bad = compute_drift(ref, simulate_drift(cur))
    assert bad["alert"] and "tenure" in bad["significant_features"] and "tenure" in bad["ks_flagged_features"]
    assert "Crypto wallet" in bad["features"]["PaymentMethod"]["unseen_categories"]
    for k in ["timestamp", "overall_status", "suggested_action", "features"]:
        assert k in bad


def test_request_monitor_metrics():
    m = RequestMonitor()
    for ms, code in [(10, 200), (20, 200), (30, 500), (40, 200)]:
        m.record(ms, code)
    m.record_failed_prediction()
    s = m.snapshot()
    assert s["requests"] == 4 and s["errors"] == 1 and s["error_rate"] == 0.25
    assert s["failed_predictions"] == 1 and s["alerts"]["error_rate"] is True
