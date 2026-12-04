import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from config import config as C
from serving.monitoring import RequestMonitor
from serving.predict import ArtifactError, Predictor
from serving.schemas import (BatchRequest, BatchResponse, CustomerRecord, HealthResponse,
                             PredictionResponse)
from src.utils import get_logger

log = get_logger("api", C.MONITORING_LOGS / "api.log")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_ROWS = 50_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.monitor = RequestMonitor()
    app.state.predictor, app.state.load_error = None, None
    try:
        app.state.predictor = Predictor(Path(os.getenv("ARTIFACT_DIR", C.ARTIFACTS)))
    except ArtifactError as e:
        app.state.load_error = str(e)
        log.error("Model failed to load: %s", e)
    yield


app = FastAPI(title="Telco Churn Prediction API", version=C.MODEL_VERSION, lifespan=lifespan)


@app.middleware("http")
async def track(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        resp = await call_next(request)
    except Exception:  # noqa: BLE001
        log.exception("Unhandled error on %s", request.url.path)
        resp = JSONResponse({"detail": "Internal server error"}, status_code=500)
    ms = (time.perf_counter() - t0) * 1000
    if request.url.path.startswith("/predict"):
        request.app.state.monitor.record(ms, resp.status_code)
        log.info("%s %s -> %s in %.1fms", request.method, request.url.path, resp.status_code, ms)
    return resp


def get_predictor(request: Request) -> Predictor:
    p = request.app.state.predictor
    if p is None:
        raise HTTPException(503, f"Model unavailable: {request.app.state.load_error}")
    return p


def _score(request: Request, df: pd.DataFrame) -> pd.DataFrame:
    p = get_predictor(request)
    try:
        return p.predict_frame(df)
    except Exception as e:  # noqa: BLE001
        request.app.state.monitor.record_failed_prediction()
        log.exception("Scoring failed")
        raise HTTPException(500, "Model scoring failed; no prediction was produced (no fallback applied).") from e


def _to_response(row, version: str) -> PredictionResponse:
    rid = row["record_id"]
    return PredictionResponse(
        record_id=None if rid is None or pd.isna(rid) else str(rid), prediction=row["prediction"],
        churn_probability=float(row["churn_probability"]), threshold=float(row["threshold"]),
        risk_category=row["risk_category"], model_version=version,
        warnings=[w.strip() for w in row["warnings"].split(";") if w.strip()])


@app.get("/")
def root():
    return {"service": "Telco Churn Prediction API", "version": C.MODEL_VERSION,
            "endpoints": ["GET /health", "POST /predict", "POST /predict/batch", "POST /predict/file",
                          "GET /metrics", "GET /docs"],
            "disclaimer": "Predictions are probabilistic estimates, not guaranteed customer outcomes."}


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    p = request.app.state.predictor
    if p is None:
        return JSONResponse(HealthResponse(status="degraded", model_loaded=False,
                                           detail=request.app.state.load_error).model_dump(), status_code=503)
    return HealthResponse(status="ok", model_loaded=True, model_version=p.version)


@app.get("/metrics")
def metrics(request: Request):
    return request.app.state.monitor.snapshot()


@app.post("/predict", response_model=PredictionResponse)
def predict(rec: CustomerRecord, request: Request):
    p = get_predictor(request)
    row = _score(request, pd.DataFrame([rec.model_dump()])).iloc[0]
    if row["status"] != "ok":
        request.app.state.monitor.record_failed_prediction()
        raise HTTPException(422, row["error"])
    return _to_response(row, p.version)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request):
    p = get_predictor(request)
    out = _score(request, pd.DataFrame([r.model_dump() for r in batch.records]))
    if (out["status"] != "ok").any():
        request.app.state.monitor.record_failed_prediction()
        raise HTTPException(422, out.loc[out["status"] != "ok", "error"].tolist()[:5])
    preds = [_to_response(r, p.version) for _, r in out.iterrows()]
    return BatchResponse(count=len(preds), model_version=p.version, predictions=preds)


@app.post("/predict/file")
async def predict_file(request: Request, file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 5 MB)")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Could not parse CSV: {e}") from e
    if len(df) == 0 or len(df) > MAX_UPLOAD_ROWS:
        raise HTTPException(400, f"CSV must contain 1..{MAX_UPLOAD_ROWS} rows")
    if not set(C.FEATURES) & set(df.columns):
        raise HTTPException(400, "CSV contains none of the expected feature columns")
    out = _score(request, df)
    failed = int((out["status"] != "ok").sum())
    if failed:
        request.app.state.monitor.record_failed_prediction()
    return Response(out.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=predictions.csv",
                             "X-Records-Total": str(len(out)), "X-Records-Failed": str(failed)})
