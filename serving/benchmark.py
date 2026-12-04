import argparse
import os
import platform
import subprocess
import sys
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from config import config as C
from serving.predict_batch import run_batch
from src.utils import get_logger, save_json, utc_now

log = get_logger("benchmark")


def pct(a, q):
    return float(np.percentile(a, q))


def latency_stats(lat_ms, wall_s, ok, fail):
    a = np.array(lat_ms)
    return {"requests": ok + fail, "successful": ok, "failed": fail, "mean_ms": float(a.mean()),
            "p50_ms": pct(a, 50), "p95_ms": pct(a, 95), "p99_ms": pct(a, 99), "min_ms": float(a.min()),
            "max_ms": float(a.max()), "std_ms": float(a.std()), "requests_per_sec": ok / wall_s,
            "wall_time_sec": wall_s}


def sample_records(n, seed=C.SEED):
    te = pd.read_csv(C.DATA_PROCESSED / "test.csv")
    s = te.sample(n, replace=n > len(te), random_state=seed)
    s = s.rename(columns={C.ID_COL: "record_id"}).drop(columns=[C.TARGET])
    s = s.astype(object).where(s.notna(), None)
    return s.to_dict(orient="records")


def wait_ready(base, timeout=40):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(f"{base}/health", timeout=1).status_code == 200:
                return
        except requests.RequestException:
            time.sleep(0.3)
    raise RuntimeError("API did not become ready")


def robustness(base, good):
    def mut(**kw):
        r = dict(good)
        r.update(kw)
        return r
    drop = lambda k: {a: b for a, b in good.items() if a != k}
    cases = [
        ("valid record", good, 200),
        ("unseen category (Contract='Lifetime')", mut(Contract="Lifetime"), 200),
        ("unseen category (PaymentMethod='Crypto')", mut(PaymentMethod="Crypto"), 200),
        ("null TotalCharges (missing value)", mut(TotalCharges=None), 200),
        ("omitted optional TotalCharges", drop("TotalCharges"), 200),
        ("extreme outlier MonthlyCharges=99999", mut(MonthlyCharges=99999), 200),
        ("extreme outlier tenure=500", mut(tenure=500), 200),
        ("impossible tenure=100000", mut(tenure=100000), 422),
        ("negative MonthlyCharges", mut(MonthlyCharges=-5), 422),
        ("wrong type tenure='abc'", mut(tenure="abc"), 422),
        ("missing required field Contract", drop("Contract"), 422),
        ("empty string category", mut(Contract=""), 422),
        ("SeniorCitizen=2", mut(SeniorCitizen=2), 422),
        ("empty JSON body", {}, 422),
    ]
    rows = []
    for name, payload, expected in cases:
        r = requests.post(f"{base}/predict", json=payload, timeout=10)
        body = r.json()
        rows.append({"case": name, "expected_status": expected, "actual_status": r.status_code,
                     "passed": r.status_code == expected,
                     "probability": body.get("churn_probability"), "warnings": body.get("warnings"),
                     "no_crash": r.status_code < 500})
    r = requests.post(f"{base}/predict", data="{not json", headers={"Content-Type": "application/json"}, timeout=10)
    rows.append({"case": "malformed JSON", "expected_status": 422, "actual_status": r.status_code,
                 "passed": r.status_code == 422, "no_crash": r.status_code < 500})
    return rows


def plot_latency(lat):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(lat, bins=40, color="#2563eb")
    for q, c in [(50, "#16a34a"), (95, "#d97706"), (99, "#dc2626")]:
        ax[0].axvline(pct(lat, q), color=c, ls="--", label=f"p{q}={pct(lat, q):.1f}ms")
    ax[0].set(xlabel="Latency (ms)", ylabel="Requests", title="Latency distribution (/predict)")
    ax[0].legend(fontsize=7)
    ax[1].plot(lat, lw=0.6, color="#2563eb")
    ax[1].set(xlabel="Request #", ylabel="Latency (ms)", title="Latency over time")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / "latency_distribution.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Benchmark the running inference service")
    ap.add_argument("--requests", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--batch-records", type=int, default=20000)
    ap.add_argument("--base-url", default=None, help="Use an already-running service instead of spawning one")
    ap.add_argument("--output", default=str(C.REPORTS / "benchmark_results.json"))
    a = ap.parse_args()

    proc, base = None, a.base_url or f"http://127.0.0.1:{a.port}"
    if a.base_url is None:
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(a.port),
                                 "--log-level", "warning"], cwd=C.ROOT, env={**os.environ, "PYTHONPATH": str(C.ROOT)})
    try:
        wait_ready(base)
        recs = sample_records(a.requests + a.warmup)
        sess = requests.Session()
        for r in recs[: a.warmup]:
            sess.post(f"{base}/predict", json=r, timeout=10)
        lat, ok, fail = [], 0, 0
        t0 = time.perf_counter()
        for r in recs[a.warmup:]:
            s = time.perf_counter()
            try:
                resp = sess.post(f"{base}/predict", json=r, timeout=10)
                good = resp.status_code == 200
            except requests.RequestException:
                good = False
            lat.append((time.perf_counter() - s) * 1000)
            ok, fail = ok + good, fail + (not good)
        online = latency_stats(lat, time.perf_counter() - t0, ok, fail)
        log.info("Online /predict: p50=%.1fms p95=%.1fms p99=%.1fms rps=%.1f ok=%d fail=%d", online["p50_ms"],
                 online["p95_ms"], online["p99_ms"], online["requests_per_sec"], ok, fail)
        plot_latency(lat)

        # API batch endpoint (100 records / request)
        blat, bok, bfail = [], 0, 0
        t0 = time.perf_counter()
        for i in range(20):
            chunk = sample_records(100, seed=i)
            s = time.perf_counter()
            good = sess.post(f"{base}/predict/batch", json={"records": chunk}, timeout=30).status_code == 200
            blat.append((time.perf_counter() - s) * 1000)
            bok, bfail = bok + good, bfail + (not good)
        api_batch = latency_stats(blat, time.perf_counter() - t0, bok, bfail)
        api_batch["records_per_request"] = 100
        api_batch["records_per_sec"] = 100 * bok / api_batch["wall_time_sec"]

        rob = robustness(base, recs[0])
        server_metrics = requests.get(f"{base}/metrics", timeout=5).json()
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=10)

    # Batch CLI path (in-process, vectorized) on replicated test data
    te = pd.read_csv(C.DATA_PROCESSED / "test.csv")
    big = pd.concat([te] * (a.batch_records // len(te) + 1)).head(a.batch_records).drop(columns=[C.TARGET])
    with tempfile.TemporaryDirectory() as d:
        big.to_csv(f"{d}/in.csv", index=False)
        batch = run_batch(f"{d}/in.csv", f"{d}/out.csv", quiet=True)
    log.info("Batch: %d records in %.2fs (%.0f rec/s)", batch["records"], batch["duration_sec"], batch["records_per_sec"])

    res = {"generated_at": utc_now(),
           "disclaimer": "Measured on this machine against a locally spawned uvicorn process (single worker, "
                         "sequential client). Results are environment-dependent and not production SLAs.",
           "environment": {"platform": platform.platform(), "python": platform.python_version(),
                           "cpu_count": os.cpu_count()},
           "config": {"requests": a.requests, "warmup": a.warmup, "batch_records": a.batch_records},
           "online_predict": online, "api_batch_predict": api_batch,
           "batch_cli": {**batch, "note": "includes CSV read, validation, scoring, CSV write and model load"},
           "robustness": {"passed": sum(r["passed"] for r in rob), "total": len(rob), "cases": rob},
           "server_side_metrics": server_metrics}
    save_json(res, a.output)
    print(f"Saved {a.output} | robustness {res['robustness']['passed']}/{res['robustness']['total']}")


if __name__ == "__main__":
    main()
