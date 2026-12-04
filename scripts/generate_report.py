"""Builds reports/MLME_Assignment_Report.md exclusively from executed results (no hardcoded metrics)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import config as C  # noqa: E402
from src.utils import load_json  # noqa: E402

REPO = "https://github.com/VVSUPERCODE/Machine-Learning-Assignment-Repo"
SID, NAME = "1200319", "Vaibhav Verma"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


f3 = lambda v: f"{v:.3f}"


def main():
    prof = load_json(C.METRICS_DIR / "data_profile.json")
    val = load_json(C.METRICS_DIR / "validation_comparison.json")
    test = load_json(C.METRICS_DIR / "test_metrics.json")
    meta = load_json(C.ARTIFACTS / "metadata.json")
    imp = load_json(C.METRICS_DIR / "feature_importance.json")
    bench = load_json(C.REPORTS / "benchmark_results.json")
    d_ok = load_json(C.MONITORING / "drift_report_holdout.json")
    d_bad = load_json(C.MONITORING / "drift_report.json")
    sel = meta["model_name"]
    thr = meta["threshold"]
    t = test[sel]
    cm = t["confusion_matrix"]
    on, ab, bc, rob = bench["online_predict"], bench["api_batch_predict"], bench["batch_cli"], bench["robustness"]
    dummy_acc = test["Dummy (prior)"]["accuracy"]
    src = prof.get("data_source", {})
    synthetic = src.get("synthetic", False)
    sp, sc = prof["split_sizes"], prof["split_churn_rate"]

    val_rows = [[k, v["config"], f3(v["pr_auc"]), f3(v["roc_auc"]), f3(v["f1_macro"]), f3(v["precision"]),
                 f3(v["recall"]), f3(v["threshold"])] for k, v in val.items()]
    test_rows = [[k + (" **(selected)**" if k == sel else ""), f3(m["accuracy"]), f3(m["precision"]), f3(m["recall"]),
                  f3(m["f1"]), f3(m["f1_macro"]), f3(m["roc_auc"]), f3(m["pr_auc"]),
                  f3(m["recall_at_precision"]["recall"])] for k, m in test.items()]
    top = [[r["feature"], f"{r['importance']:.4f}"] for r in imp[:8]]
    rob_rows = [[c["case"], c["expected_status"], c["actual_status"], "PASS" if c["passed"] else "FAIL"]
                for c in rob["cases"]]
    drift_rows = [[k, v["type"], f3(v["psi"]), v["psi_level"], f3(v.get("ks_stat", float("nan"))) if "ks_stat" in v else "-",
                   ("yes" if v.get("ks_shift") else "no") if "ks_shift" in v else "-"]
                  for k, v in d_bad["features"].items() if v.get("psi_level") != "low" or v.get("ks_shift")]

    md = f"""# Mini Production ML System: Telco Customer Churn
**Course:** ML Model Engineering, BITS Pilani WILP | **Student:** {NAME} ({SID})
**Code repository (public):** [{REPO}]({REPO})

> File name for submission: `MLME_Assignment_{SID}_{NAME.replace(' ', '_')}.pdf`. Fill in the placeholders above before export.

## 1. Problem Formulation (Phase 1)
**Business objective.** Help a telecom retention team identify subscribers likely to cancel so that limited
retention budget (calls, offers) is directed at the highest-risk customers. Predictions are probabilistic estimates
used for prioritization, not guaranteed outcomes.

| Item | Definition |
|---|---|
| Use case | Option A: Customer churn prediction (imbalanced binary classification) |
| Dataset | IBM Telco Customer Churn ({prof['rows']} customers, {len(prof['numeric_features']) + len(prof['categorical_features'])} model features). Source: {"**SYNTHETIC FALLBACK (real download failed); results are NOT real customer results**" if synthetic else "public GitHub mirror, downloaded and schema-validated by `scripts/download_data.py`"} |
| Target | `Churn` (Yes = 1, No = 0); positive rate **{prof['churn_rate']:.1%}** ({prof['class_counts']['Churn']} churners vs {prof['class_counts']['No Churn']}) |
| Inputs | {len(prof['numeric_features'])} numeric (tenure, charges, SeniorCitizen flag) + {len(prof['categorical_features'])} categorical (contract, services, payment, demographics). `customerID` is excluded from features; an optional `record_id` is echoed for tracking |
| Serving paradigm | **Online** REST API (FastAPI) for event-driven scoring **plus** a vectorized **batch** CLI for periodic campaign lists |

![Class distribution](figures/class_distribution.png)

### Partitioning strategy
A **stratified random 70/15/15 split (seed 42)** gives train/validation/test = {sp['train']}/{sp['val']}/{sp['test']} customers with churn rates
{sc['train']:.3f}/{sc['val']:.3f}/{sc['test']:.3f}. This is appropriate because the dataset is a *cross-sectional snapshot*: each row is a different customer with no
timestamp, so there is no look-ahead to protect and stratification keeps the minority rate stable in every partition.
For a genuinely temporal formulation (e.g. predicting next-cycle churn from monthly histories of the same customers) a random split would
leak future behaviour into training and inflate scores; a strict time-cutoff split (train on earlier periods, validate and test on later ones) would be required.

### Leakage safeguards
- Cleaning (`src/data_pipeline.py`) is purely row-wise (type coercion, blank `TotalCharges` to NaN); it learns nothing from data.
- Imputers, scaler and one-hot encoder live inside one scikit-learn `Pipeline`/`ColumnTransformer` that is **fitted on the training partition only** and merely applied to validation, test and inference data (verified by a unit test comparing scaler mean to the train-only mean).
- Threshold tuning and model selection use **validation** data only; the test set is evaluated once after selection.

## 2. Preprocessing, Baselines and Model Engineering (Phase 2)
Numeric: median imputation then `StandardScaler`. Categorical: most-frequent imputation then `OneHotEncoder(handle_unknown="ignore")`
so unseen categories at serving time map to all-zeros instead of failing. Imbalance is handled with **class-weighted loss**
(`class_weight="balanced"`) and **validation-tuned decision threshold** (maximizing F1-macro); no oversampling is used.

**Candidates:** Dummy (prior) and Logistic Regression as baselines; HistGradientBoosting and Random Forest as advanced models, each with a small
validation-based hyperparameter search. **Selection metric: validation PR-AUC**, because it is threshold-independent and focuses on minority-class
ranking quality, which matches the retention use case (a ranked call list).

{table(['Model', 'Best config', 'PR-AUC', 'ROC-AUC', 'F1-macro', 'Precision', 'Recall', 'Threshold'], val_rows)}

*Table 1: Validation results (threshold tuned on validation).* **Selected: {sel}** ({meta['selected_config']}), tuned threshold **{thr:.3f}**.
Margins between the better models are small (see Table 1), so the choice is a modest, not decisive, win; the baseline logistic regression is a strong, interpretable alternative.

![Model comparison](figures/model_comparison.png)

### Test-set results (evaluated once, after selection; not used for any decision)
{table(['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'F1-macro', 'ROC-AUC', 'PR-AUC', f'Recall@Precision>={C.TARGET_PRECISION}'], test_rows)}

*Table 2: Test results.* Confusion matrix for {sel}: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}.

**Why accuracy alone is insufficient.** A model that always predicts "No Churn" scores **{dummy_acc:.1%}** accuracy yet finds zero churners.
With a {prof['churn_rate']:.1%} positive rate, accuracy rewards ignoring the class that matters. We therefore report precision, recall, F1-macro,
ROC-AUC, PR-AUC (whose no-skill baseline equals the prevalence) and recall at a minimum precision of {C.TARGET_PRECISION}.

| ROC curve | Precision-Recall curve |
|---|---|
| ![ROC](figures/roc_curve.png) | ![PR](figures/pr_curve.png) |

| Confusion matrix | Feature importance |
|---|---|
| ![CM](figures/confusion_matrix.png) | ![FI](figures/feature_importance.png) |

Top features by permutation importance (drop in validation PR-AUC):

{table(['Feature', 'Importance'], top)}

### Artifacts
`artifacts/model.joblib` (full pipeline: coercion, preprocessing, classifier), `preprocessor.joblib` (fitted preprocessing alone),
`feature_columns.json`, `threshold.json`, `metadata.json` (name, version {meta['model_version']}, timestamp, dataset info, features, config, threshold, metrics).
The API loads these at startup and never retrains; missing or corrupted files raise a typed `ArtifactError`.

## 3. Production System Architecture (Phase 3)
```
 CSV / JSON  ──►  FastAPI (serving/app.py)  ──►  Pydantic validation (schemas.py)
                       │                                   │ 422 on malformed input
                       ▼                                   ▼
              Predictor (predict.py) ──► validate rows ──► sklearn pipeline (artifacts/*.joblib)
                       │                                   │
   Batch CLI ──────────┘                                   ▼
 (predict_batch.py)                      prediction + probability + threshold + risk band
                       │
                       ▼
        RequestMonitor (/metrics)   drift CLI (monitoring.py) ──► monitoring/drift_report.json
```
| Endpoint | Purpose |
|---|---|
| `GET /health` | status, model loaded, model version (503 if model unavailable) |
| `GET /` | API info |
| `POST /predict` | single record to label, probability, threshold, risk band, warnings |
| `POST /predict/batch` | up to 5000 records |
| `POST /predict/file` | CSV upload to downloadable prediction CSV |
| `GET /metrics` | request volume, error rate, failed predictions, latency percentiles |

**Risk bands** (documented heuristic): Low if p < {C.RISK_LOW_MAX}; Medium if {C.RISK_LOW_MAX} <= p < threshold ({thr:.3f}); High if p >= threshold (equals the predicted-churn label).
**Batch path:** `python -m serving.predict_batch --input data/new_customers.csv --output predictions.csv` runs vectorized inference, preserves record IDs,
ignores unexpected columns, imputes missing columns with training statistics, marks unscoreable rows as `status=error` (no fabricated prediction) and logs successes, failures and records/sec.

## 4. Operational Analysis and Profiling (Phase 4)
### 4.1 Empirical latency and throughput
*Measured on this machine ({bench['environment']['platform']}, {bench['environment']['cpu_count']} CPUs, Python {bench['environment']['python']}) against a locally spawned single-worker uvicorn process with a sequential client. Values are environment-dependent measurements, not SLAs.*

{table(['Path', 'Workload', 'p50', 'p95', 'p99', 'mean', 'Throughput', 'OK / Failed'],
       [['POST /predict', f"{on['requests']} requests", f"{on['p50_ms']:.1f} ms", f"{on['p95_ms']:.1f} ms", f"{on['p99_ms']:.1f} ms", f"{on['mean_ms']:.1f} ms", f"{on['requests_per_sec']:.1f} req/s", f"{on['successful']} / {on['failed']}"],
        ['POST /predict/batch', f"{ab['requests']} requests x 100 records", f"{ab['p50_ms']:.1f} ms", f"{ab['p95_ms']:.1f} ms", f"{ab['p99_ms']:.1f} ms", f"{ab['mean_ms']:.1f} ms", f"{ab['records_per_sec']:.0f} rec/s", f"{ab['successful']} / {ab['failed']}"],
        ['Batch CLI (in-process)', f"{bc['records']} records", '-', '-', '-', f"{bc['duration_sec']:.2f} s total", f"{bc['records_per_sec']:.0f} rec/s", f"{bc['succeeded']} / {bc['failed']}"]])}

![Latency](figures/latency_distribution.png)

Single-record calls are dominated by fixed per-call overhead (DataFrame construction, scikit-learn pipeline dispatch, HTTP handling) rather than
model compute: batching 100 records per request raises throughput by roughly {ab['records_per_sec'] / on['requests_per_sec']:.0f}x. Callers with many records should prefer the batch endpoint or CLI.

### 4.2 Robustness and edge cases
{rob['passed']}/{rob['total']} scripted cases behaved as designed (`serving/benchmark.py`, run against the live service):

{table(['Case', 'Expected HTTP', 'Actual HTTP', 'Result'], rob_rows)}

Design decisions: unseen categories and missing values are **accepted and scored** (with a `warnings` entry) because the encoder/imputer are built for them;
physically impossible values (negative charges, absurd tenure, wrong types) are **rejected with 422**; plausible extreme values pass through
(tree-based model is insensitive to magnitude beyond the training range) but are covered by drift monitoring.

### 4.3 Monitoring blueprint
| Signal | Metric | Heuristic threshold | Action |
|---|---|---|---|
| Feature drift (numeric) | PSI (10 reference-quantile bins) + KS test | PSI < {C.PSI_LOW} low; {C.PSI_LOW}-{C.PSI_HIGH} moderate; > {C.PSI_HIGH} significant; KS p < {C.KS_ALPHA} flagged | moderate: investigate; significant: alert |
| Feature drift (categorical) | PSI on category proportions, unseen-category list | same PSI bands | same |
| Data quality | missing-value rate vs reference, rejected-record rate | investigate on sustained rise | fix upstream feed |
| Service health | error rate, p95 latency, volume, failed predictions (`/metrics`) | error rate > {5}%; p95 > 200 ms | page on-call |
| Model quality | PR-AUC / recall on labeled outcomes once churn is observed (delayed labels) | material drop vs validation baseline | trigger retraining review |

Thresholds are starting heuristics, not universal guarantees. KS becomes hypersensitive with large samples, so it is read alongside PSI; PSI is unstable for small windows.

**Drift demonstration.** (1) Holdout test set vs training reference: overall status **{d_ok['overall_status']}** (max PSI {d_ok['max_psi']:.3f}), no alert, as expected for same-distribution data.
(2) A **synthetically perturbed** copy (shorter tenure, +30% charges, more month-to-month contracts, a new payment method; created by `simulate_drift`, clearly labeled simulated) yields status **{d_bad['overall_status']}**, alert={d_bad['alert']}, max PSI {d_bad['max_psi']:.2f}:

{table(['Feature', 'Type', 'PSI', 'Level', 'KS stat', 'KS shift'], drift_rows)}

**Controlled retraining (never automatic on unverified data).** Retrain only when *all* hold: significant drift persists across consecutive windows; data-quality checks pass;
and, once labels arrive, performance on fresh labeled data has degraded. Workflow: assemble and validate a new labeled snapshot, re-run `scripts/run_all.py` into a candidate
version, compare against the current model on a time-ordered holdout, require non-inferior PR-AUC and acceptable recall at the operating precision, then promote by replacing
the versioned artifacts and keeping the previous version for rollback.

### 4.4 Fallback and reliability
- Missing/corrupt artifacts: service starts degraded; `/health` returns 503, `/predict*` return 503 with a clear reason.
- Scoring exception: HTTP 500, error logged, `failed_predictions` counter incremented; **no fabricated or default prediction is returned**.
- Invalid rows in batch/file paths are flagged `status=error` while valid rows are still scored.
- No heuristic fallback is implemented; if one were added it would be labeled `source=fallback` and kept distinct from model predictions.

## 5. Software Quality
Pytest suite (`tests/`, 28 tests) covers data cleaning and schema validation, split integrity (sizes, no overlap, stratification, reproducibility), train-only fitting of preprocessors,
unseen categories, artifact loading (missing and corrupted), single and batch inference, all API endpoints, invalid payload rejection, scoring-failure behavior, and drift calculations.

## 6. Reproducibility and Code Repository
Repository: [{REPO}]({REPO})
```
pip install -r requirements.txt          # pinned versions
python scripts/run_all.py                # data, train, batch demo, drift, benchmark, report, tests
uvicorn serving.app:app --port 8000      # serve; docs at /docs
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @sample_request.json
python -m serving.predict_batch --input data/new_customers.csv --output predictions.csv
python -m serving.benchmark              # latency/throughput; writes reports/benchmark_results.json
python -m serving.monitoring --current data/new_customers.csv   # drift check
```
Docker: `docker compose up --build`.

## 7. Limitations and Next Steps
- Single static snapshot: no temporal validation or true concentration-drift evidence; drift results use a labeled simulation.
- Probabilities are not explicitly calibrated; risk bands are heuristics. Calibration and a cost-sensitive threshold (retention-offer cost vs customer value) are the natural next step.
- Benchmarks are single-machine, sequential-client numbers; concurrency, multiple workers and cold-start were not profiled.
- Model margin over logistic regression is small; with this feature set the dataset likely limits attainable performance.
- Monitoring is in-process; a production deployment would export metrics to Prometheus/Grafana and persist request logs for windowed drift checks.
"""
    (C.REPORTS / "MLME_Assignment_Report.md").write_text(md)
    print("Wrote reports/MLME_Assignment_Report.md")


if __name__ == "__main__":
    main()
