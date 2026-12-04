# Mini Production ML System: Telco Customer Churn
**Course:** ML Model Engineering, BITS Pilani WILP | **Student:** Vaibhav Verma (1200319)
**Code repository (public):** [https://github.com/VVSUPERCODE/Machine-Learning-Assignment-Repo](https://github.com/VVSUPERCODE/Machine-Learning-Assignment-Repo)

> File name for submission: `MLME_Assignment_1200319_Vaibhav_Verma.pdf`. Fill in the placeholders above before export.

## 1. Problem Formulation (Phase 1)
**Business objective.** Help a telecom retention team identify subscribers likely to cancel so that limited
retention budget (calls, offers) is directed at the highest-risk customers. Predictions are probabilistic estimates
used for prioritization, not guaranteed outcomes.

| Item | Definition |
|---|---|
| Use case | Option A: Customer churn prediction (imbalanced binary classification) |
| Dataset | IBM Telco Customer Churn (7043 customers, 19 model features). Source: public GitHub mirror, downloaded and schema-validated by `scripts/download_data.py` |
| Target | `Churn` (Yes = 1, No = 0); positive rate **26.5%** (1869 churners vs 5174) |
| Inputs | 4 numeric (tenure, charges, SeniorCitizen flag) + 15 categorical (contract, services, payment, demographics). `customerID` is excluded from features; an optional `record_id` is echoed for tracking |
| Serving paradigm | **Online** REST API (FastAPI) for event-driven scoring **plus** a vectorized **batch** CLI for periodic campaign lists |

![Class distribution](figures/class_distribution.png)

### Partitioning strategy
A **stratified random 70/15/15 split (seed 42)** gives train/validation/test = 4930/1056/1057 customers with churn rates
0.265/0.265/0.266. This is appropriate because the dataset is a *cross-sectional snapshot*: each row is a different customer with no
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

| Model | Best config | PR-AUC | ROC-AUC | F1-macro | Precision | Recall | Threshold |
|---|---|---|---|---|---|---|---|
| Dummy (prior) | default | 0.265 | 0.500 | 0.424 | 0.000 | 0.000 | 0.270 |
| Logistic Regression | C=1.0 | 0.631 | 0.845 | 0.749 | 0.657 | 0.596 | 0.731 |
| HistGradientBoosting | lr=0.03,depth=3 | 0.650 | 0.849 | 0.743 | 0.576 | 0.718 | 0.613 |
| Random Forest | leaf=15 | 0.632 | 0.846 | 0.743 | 0.578 | 0.711 | 0.590 |

*Table 1: Validation results (threshold tuned on validation).* **Selected: HistGradientBoosting** (lr=0.03,depth=3), tuned threshold **0.613**.
Margins between the better models are small (see Table 1), so the choice is a modest, not decisive, win; the baseline logistic regression is a strong, interpretable alternative.

![Model comparison](figures/model_comparison.png)

### Test-set results (evaluated once, after selection; not used for any decision)
| Model | Accuracy | Precision | Recall | F1 | F1-macro | ROC-AUC | PR-AUC | Recall@Precision>=0.5 |
|---|---|---|---|---|---|---|---|---|
| Dummy (prior) | 0.734 | 0.000 | 0.000 | 0.000 | 0.423 | 0.500 | 0.266 | 0.000 |
| Logistic Regression | 0.811 | 0.688 | 0.527 | 0.597 | 0.737 | 0.845 | 0.659 | 0.815 |
| HistGradientBoosting **(selected)** | 0.782 | 0.584 | 0.633 | 0.608 | 0.728 | 0.837 | 0.664 | 0.790 |
| Random Forest | 0.790 | 0.598 | 0.641 | 0.619 | 0.737 | 0.842 | 0.670 | 0.819 |

*Table 2: Test results.* Confusion matrix for HistGradientBoosting: TN=649, FP=127, FN=103, TP=178.

**Why accuracy alone is insufficient.** A model that always predicts "No Churn" scores **73.4%** accuracy yet finds zero churners.
With a 26.5% positive rate, accuracy rewards ignoring the class that matters. We therefore report precision, recall, F1-macro,
ROC-AUC, PR-AUC (whose no-skill baseline equals the prevalence) and recall at a minimum precision of 0.5.

| ROC curve | Precision-Recall curve |
|---|---|
| ![ROC](figures/roc_curve.png) | ![PR](figures/pr_curve.png) |

| Confusion matrix | Feature importance |
|---|---|
| ![CM](figures/confusion_matrix.png) | ![FI](figures/feature_importance.png) |

Top features by permutation importance (drop in validation PR-AUC):

| Feature | Importance |
|---|---|
| tenure | 0.1211 |
| Contract | 0.1056 |
| InternetService | 0.0315 |
| MonthlyCharges | 0.0250 |
| TotalCharges | 0.0232 |
| TechSupport | 0.0177 |
| OnlineSecurity | 0.0130 |
| PaperlessBilling | 0.0121 |

### Artifacts
`artifacts/model.joblib` (full pipeline: coercion, preprocessing, classifier), `preprocessor.joblib` (fitted preprocessing alone),
`feature_columns.json`, `threshold.json`, `metadata.json` (name, version 1.0.0, timestamp, dataset info, features, config, threshold, metrics).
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

**Risk bands** (documented heuristic): Low if p < 0.3; Medium if 0.3 <= p < threshold (0.613); High if p >= threshold (equals the predicted-churn label).
**Batch path:** `python -m serving.predict_batch --input data/new_customers.csv --output predictions.csv` runs vectorized inference, preserves record IDs,
ignores unexpected columns, imputes missing columns with training statistics, marks unscoreable rows as `status=error` (no fabricated prediction) and logs successes, failures and records/sec.

## 4. Operational Analysis and Profiling (Phase 4)
### 4.1 Empirical latency and throughput
*Measured on this machine (Linux-6.18.44-fc-v1098-x86_64-with-glibc2.39, 2 CPUs, Python 3.13.18) against a locally spawned single-worker uvicorn process with a sequential client. Values are environment-dependent measurements, not SLAs.*

| Path | Workload | p50 | p95 | p99 | mean | Throughput | OK / Failed |
|---|---|---|---|---|---|---|---|
| POST /predict | 500 requests | 40.4 ms | 53.4 ms | 62.7 ms | 41.9 ms | 23.9 req/s | 500 / 0 |
| POST /predict/batch | 20 requests x 100 records | 47.5 ms | 60.1 ms | 62.8 ms | 49.4 ms | 1755 rec/s | 20 / 0 |
| Batch CLI (in-process) | 20000 records | - | - | - | 0.48 s total | 41993 rec/s | 20000 / 0 |

![Latency](figures/latency_distribution.png)

Single-record calls are dominated by fixed per-call overhead (DataFrame construction, scikit-learn pipeline dispatch, HTTP handling) rather than
model compute: batching 100 records per request raises throughput by roughly 74x. Callers with many records should prefer the batch endpoint or CLI.

### 4.2 Robustness and edge cases
15/15 scripted cases behaved as designed (`serving/benchmark.py`, run against the live service):

| Case | Expected HTTP | Actual HTTP | Result |
|---|---|---|---|
| valid record | 200 | 200 | PASS |
| unseen category (Contract='Lifetime') | 200 | 200 | PASS |
| unseen category (PaymentMethod='Crypto') | 200 | 200 | PASS |
| null TotalCharges (missing value) | 200 | 200 | PASS |
| omitted optional TotalCharges | 200 | 200 | PASS |
| extreme outlier MonthlyCharges=99999 | 200 | 200 | PASS |
| extreme outlier tenure=500 | 200 | 200 | PASS |
| impossible tenure=100000 | 422 | 422 | PASS |
| negative MonthlyCharges | 422 | 422 | PASS |
| wrong type tenure='abc' | 422 | 422 | PASS |
| missing required field Contract | 422 | 422 | PASS |
| empty string category | 422 | 422 | PASS |
| SeniorCitizen=2 | 422 | 422 | PASS |
| empty JSON body | 422 | 422 | PASS |
| malformed JSON | 422 | 422 | PASS |

Design decisions: unseen categories and missing values are **accepted and scored** (with a `warnings` entry) because the encoder/imputer are built for them;
physically impossible values (negative charges, absurd tenure, wrong types) are **rejected with 422**; plausible extreme values pass through
(tree-based model is insensitive to magnitude beyond the training range) but are covered by drift monitoring.

### 4.3 Monitoring blueprint
| Signal | Metric | Heuristic threshold | Action |
|---|---|---|---|
| Feature drift (numeric) | PSI (10 reference-quantile bins) + KS test | PSI < 0.1 low; 0.1-0.2 moderate; > 0.2 significant; KS p < 0.05 flagged | moderate: investigate; significant: alert |
| Feature drift (categorical) | PSI on category proportions, unseen-category list | same PSI bands | same |
| Data quality | missing-value rate vs reference, rejected-record rate | investigate on sustained rise | fix upstream feed |
| Service health | error rate, p95 latency, volume, failed predictions (`/metrics`) | error rate > 5%; p95 > 200 ms | page on-call |
| Model quality | PR-AUC / recall on labeled outcomes once churn is observed (delayed labels) | material drop vs validation baseline | trigger retraining review |

Thresholds are starting heuristics, not universal guarantees. KS becomes hypersensitive with large samples, so it is read alongside PSI; PSI is unstable for small windows.

**Drift demonstration.** (1) Holdout test set vs training reference: overall status **low** (max PSI 0.017), no alert, as expected for same-distribution data.
(2) A **synthetically perturbed** copy (shorter tenure, +30% charges, more month-to-month contracts, a new payment method; created by `simulate_drift`, clearly labeled simulated) yields status **significant**, alert=True, max PSI 3.17:

| Feature | Type | PSI | Level | KS stat | KS shift |
|---|---|---|---|---|---|
| tenure | numeric | 3.170 | significant | 0.494 | yes |
| MonthlyCharges | numeric | 1.370 | significant | 0.273 | yes |
| TotalCharges | numeric | 1.477 | significant | 0.234 | yes |
| Contract | categorical | 0.331 | significant | - | - |
| PaymentMethod | categorical | 1.501 | significant | - | - |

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
Repository: [https://github.com/VVSUPERCODE/Machine-Learning-Assignment-Repo](https://github.com/VVSUPERCODE/Machine-Learning-Assignment-Repo)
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
