# Mini Production ML System: Telco Customer Churn

End-to-end churn prediction (BITS Pilani WILP, ML Model Engineering): leakage-free preprocessing, class-weighted models with
validation-tuned threshold, serialized artifacts, FastAPI online serving, batch CLI, latency/throughput benchmarking and drift monitoring.

- **Data:** IBM Telco Customer Churn (auto-downloaded and validated; a clearly flagged *synthetic* fallback is used only if download fails).
- **Split:** stratified 70/15/15, seed 42. Preprocessing fitted on train only. Threshold/model selection on validation only.
- **Report:** `reports/MLME_Assignment_Report.md` (generated from executed results by `scripts/generate_report.py`).

## Quickstart
```bash
pip install -r requirements.txt
python scripts/run_all.py            # data -> train -> batch demo -> drift -> benchmark -> report -> tests
```
Or step by step:
```bash
python scripts/download_data.py && python -m src.data_pipeline   # ingest, validate, split, reference data
python -m src.train                                              # train, evaluate, write artifacts/ and reports/
uvicorn serving.app:app --port 8000                              # API (Swagger UI at /docs)
pytest -q
```

## Online API
```bash
curl localhost:8000/health
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @sample_request.json
curl -X POST localhost:8000/predict/file -F "file=@data/new_customers.csv" -o predictions.csv
curl localhost:8000/metrics
```
`/predict` returns `prediction`, `churn_probability`, `threshold`, `risk_category` (Low < 0.30 <= Medium < threshold <= High), `warnings`
(e.g. unseen category, imputed values). Malformed payloads get HTTP 422; if the model can't load, `/health` and `/predict*` return 503;
a scoring failure returns 500 and never a fabricated prediction. Predictions are probabilistic estimates, not guaranteed outcomes.

## Batch
```bash
python -m serving.predict_batch --input data/new_customers.csv --output predictions.csv
```
`data/new_customers.csv` contains 100 holdout customers plus 4 deliberate edge cases (unseen category, blank TotalCharges, non-numeric tenure,
negative charge) and an unexpected column. Invalid rows are marked `status=error`; valid rows are still scored.

## Benchmark and monitoring
```bash
python -m serving.benchmark --requests 500                      # spawns the API, writes reports/benchmark_results.json
python -m serving.monitoring --current data/new_customers.csv   # PSI + KS drift vs training reference -> monitoring/drift_report.json
```
Benchmark numbers are environment-dependent. `monitoring/drift_report.json` is a **simulated-drift demonstration**;
`drift_report_holdout.json` is the real holdout comparison. Thresholds (PSI 0.10/0.20, KS p < 0.05) are heuristics.
Retraining is never automatic; see the report, section 4.3.

## Layout
```
config/config.py      central settings          src/        data_pipeline, preprocessing, train, evaluate, metrics
serving/              app, schemas, predict, predict_batch, benchmark, monitoring
artifacts/            model.joblib, preprocessor.joblib, feature_columns/metadata/threshold.json
tests/                pytest suite (28 tests)   scripts/    download_data, run_all, generate_report
```
Docker: `docker compose up --build` (mounts `artifacts/`; run training first).
