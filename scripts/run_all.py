"""End-to-end pipeline: data -> train -> sample batch -> drift reports -> benchmark -> report -> tests."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import config as C  # noqa: E402


def sh(*args):
    print(f"\n>>> {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable, *args], cwd=ROOT)
    if r.returncode:
        sys.exit(f"Step failed: {' '.join(args)}")


def make_sample():
    te = pd.read_csv(C.DATA_PROCESSED / "test.csv")
    s = te.drop(columns=[C.TARGET]).head(100)
    e = s.head(4).copy().astype({"tenure": object, "MonthlyCharges": object, "TotalCharges": object})
    i = e.index
    e.loc[i[0], [C.ID_COL, "Contract"]] = ["EDGE-unseen-category", "Lifetime"]
    e.loc[i[1], C.ID_COL], e.loc[i[1], "TotalCharges"] = "EDGE-blank-total", np.nan
    e.loc[i[2], C.ID_COL], e.loc[i[2], "tenure"] = "EDGE-invalid-tenure", "abc"
    e.loc[i[3], C.ID_COL], e.loc[i[3], "MonthlyCharges"] = "EDGE-negative-charge", -10
    pd.concat([s, e]).assign(unexpected_col="x").to_csv(C.SAMPLE_INPUT, index=False)


def drift_reports():
    from serving.monitoring import run_drift, simulate_drift
    te = pd.read_csv(C.DATA_PROCESSED / "test.csv")[C.FEATURES]
    run_drift(te, C.MONITORING / "drift_report_holdout.json", "holdout_test_set")
    run_drift(simulate_drift(te), C.MONITORING / "drift_report.json", "SIMULATED_drift_demo")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--requests", default="500")
    a = ap.parse_args()
    sh("scripts/download_data.py")
    sh("-m", "src.data_pipeline")
    sh("-m", "src.train")
    make_sample()
    sh("-m", "serving.predict_batch", "--input", "data/new_customers.csv", "--output", "reports/sample_predictions.csv")
    drift_reports()
    sh("-m", "serving.benchmark", "--requests", a.requests)
    sh("scripts/generate_report.py")
    if not a.skip_tests:
        sh("-m", "pytest", "-q")
    print("\nDONE. Report: reports/MLME_Assignment_Report.md")
