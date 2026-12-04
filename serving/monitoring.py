import argparse
import threading
from collections import deque

import numpy as np
import pandas as pd
from scipy import stats

from config import config as C
from src.utils import get_logger, save_json, utc_now

log = get_logger("monitoring", C.MONITORING_LOGS / "monitoring.log")
EPS = 1e-4

# Operational alert heuristics (starting points, tune with real traffic)
ERROR_RATE_ALERT = 0.05
P95_LATENCY_ALERT_MS = 200.0


# ---------------------------------------------------------------- drift metrics
def _psi_from_props(ref, cur) -> float:
    ref, cur = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = C.PSI_BINS) -> float:
    ref, cur = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return _psi_from_props(r, c)


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    ref, cur = ref.dropna().astype(str), cur.dropna().astype(str)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    cats = sorted(set(ref) | set(cur))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi_from_props(r, c)


def psi_level(v: float, low: float = C.PSI_LOW, high: float = C.PSI_HIGH) -> str:
    if np.isnan(v):
        return "unknown"
    return "low" if v < low else ("moderate" if v <= high else "significant")


def compute_drift(ref: pd.DataFrame, cur: pd.DataFrame, psi_low: float = C.PSI_LOW,
                  psi_high: float = C.PSI_HIGH, ks_alpha: float = C.KS_ALPHA, label: str = "current") -> dict:
    feats = {}
    for c in C.FEATURES:
        if c not in cur:
            feats[c] = {"error": "column missing in current data"}
            continue
        is_cat = c in C.CATEGORICAL_FEATURES or ref[c].nunique() <= 10  # low-cardinality numerics: category PSI
        entry = {"type": "categorical" if c in C.CATEGORICAL_FEATURES else "numeric",
                 "missing_rate_ref": float(ref[c].isna().mean()), "missing_rate_cur": float(cur[c].isna().mean())}
        entry["psi"] = psi_categorical(ref[c], cur[c]) if is_cat else psi_numeric(ref[c], cur[c])
        entry["psi_level"] = psi_level(entry["psi"], psi_low, psi_high)
        if c in C.NUMERIC_FEATURES:
            r, q = pd.to_numeric(ref[c], errors="coerce").dropna(), pd.to_numeric(cur[c], errors="coerce").dropna()
            if len(r) and len(q):
                ks = stats.ks_2samp(r, q)
                entry.update(ks_stat=float(ks.statistic), ks_pvalue=float(ks.pvalue),
                             ks_shift=bool(ks.pvalue < ks_alpha))
        else:
            seen = set(ref[c].dropna().astype(str))
            entry["unseen_categories"] = sorted(set(cur[c].dropna().astype(str)) - seen)
        feats[c] = entry
    scored = {k: v for k, v in feats.items() if "psi" in v and not np.isnan(v["psi"])}
    sig = [k for k, v in scored.items() if v["psi_level"] == "significant"]
    mod = [k for k, v in scored.items() if v["psi_level"] == "moderate"]
    ks_flag = [k for k, v in feats.items() if v.get("ks_shift")]
    status = "significant" if sig else ("moderate" if mod else "low")
    action = {
        "low": "No action. Continue routine monitoring.",
        "moderate": "Investigate flagged features (data pipeline changes, seasonality, new segments); watch next window.",
        "significant": "ALERT: validate data quality, then review model performance on freshly labeled data; "
                       "retrain only if drift persists and quality checks pass (no automatic retraining).",
    }[status]
    return {
        "label": label, "timestamp": utc_now(), "n_reference": int(len(ref)), "n_current": int(len(cur)),
        "thresholds": {"psi_low": psi_low, "psi_high": psi_high, "ks_alpha": ks_alpha},
        "overall_status": status, "alert": status == "significant",
        "significant_features": sig, "moderate_features": mod, "ks_flagged_features": ks_flag,
        "max_psi": max((v["psi"] for v in scored.values()), default=None),
        "suggested_action": action,
        "caveats": ["PSI/KS thresholds are heuristics, not guarantees.",
                    "KS p-values become very sensitive on large samples; weigh with PSI.",
                    "PSI is unstable for small current samples (n<200 flagged)." if len(cur) < 200 else
                    "Sample size adequate for PSI."],
        "features": feats,
    }


def simulate_drift(df: pd.DataFrame, seed: int = C.SEED) -> pd.DataFrame:
    """Create a SYNTHETICALLY drifted copy (demo only): newer customers, higher prices, more monthly contracts."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["tenure"] = (d["tenure"] * 0.4).round().astype(int)
    d["MonthlyCharges"] = (d["MonthlyCharges"] * 1.3).round(2)
    d["TotalCharges"] = (d["tenure"] * d["MonthlyCharges"]).round(2)
    flip = rng.random(len(d)) < 0.6
    d.loc[flip, "Contract"] = "Month-to-month"
    d.loc[rng.random(len(d)) < 0.2, "PaymentMethod"] = "Crypto wallet"
    return d


def run_drift(current: pd.DataFrame, output=C.MONITORING / "drift_report.json", label="current") -> dict:
    ref = pd.read_csv(C.DATA_REFERENCE / "reference.csv")
    rep = compute_drift(ref, current, label=label)
    save_json(rep, output)
    log.info("Drift [%s]: status=%s alert=%s max_psi=%.3f -> %s", label, rep["overall_status"], rep["alert"],
             rep["max_psi"] or 0, output)
    return rep


# ---------------------------------------------------------------- operational metrics
class RequestMonitor:
    """In-process request metrics: volume, error rate, failed predictions, latency percentiles."""

    def __init__(self, window: int = 2000):
        self._lock = threading.Lock()
        self.latencies = deque(maxlen=window)
        self.requests = self.errors = self.failed_predictions = self.records = 0
        self.started = utc_now()

    def record(self, latency_ms: float, status_code: int, n_records: int = 1):
        with self._lock:
            self.requests += 1
            self.latencies.append(latency_ms)
            if status_code >= 400:
                self.errors += 1
            else:
                self.records += n_records

    def record_failed_prediction(self):
        with self._lock:
            self.failed_predictions += 1

    def snapshot(self) -> dict:
        with self._lock:
            lat = np.array(self.latencies) if self.latencies else np.array([0.0])
            rate = self.errors / self.requests if self.requests else 0.0
            p95 = float(np.percentile(lat, 95))
            return {
                "since": self.started, "requests": self.requests, "predicted_records": self.records,
                "errors": self.errors, "error_rate": round(rate, 4), "failed_predictions": self.failed_predictions,
                "latency_ms": {"mean": float(lat.mean()), "p50": float(np.percentile(lat, 50)), "p95": p95,
                               "p99": float(np.percentile(lat, 99))},
                "alerts": {"error_rate": rate > ERROR_RATE_ALERT, "p95_latency": p95 > P95_LATENCY_ALERT_MS},
            }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Feature drift check against the training reference data")
    ap.add_argument("--current", required=True, help="CSV with production-like feature data")
    ap.add_argument("--output", default=str(C.MONITORING / "drift_report.json"))
    ap.add_argument("--label", default="current")
    a = ap.parse_args()
    r = run_drift(pd.read_csv(a.current), a.output, a.label)
    print(f"status={r['overall_status']} alert={r['alert']} significant={r['significant_features']}")
