import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from config import config as C
from serving.predict import ArtifactError, Predictor
from src.utils import get_logger

log = get_logger("predict_batch", C.MONITORING_LOGS / "batch.log")


def run_batch(input_path, output_path, predictor: Predictor | None = None, quiet: bool = False) -> dict:
    t0 = time.perf_counter()
    predictor = predictor or Predictor()
    df = pd.read_csv(input_path)
    present = [c for c in C.FEATURES if c in df.columns]
    if not present:
        raise ValueError("Input contains none of the expected feature columns")
    missing = [c for c in C.FEATURES if c not in df.columns]
    extra = [c for c in df.columns if c not in C.FEATURES and c not in ("customerID", "record_id", "id", C.TARGET)]
    if missing:
        log.warning("Missing columns (imputed with training statistics): %s", missing)
    if extra:
        log.warning("Ignoring unexpected columns: %s", extra)
    out = predictor.predict_frame(df)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    secs = time.perf_counter() - t0
    failed = int((out["status"] != "ok").sum())
    stats = {"input": str(input_path), "output": str(output_path), "records": len(out),
             "succeeded": len(out) - failed, "failed": failed, "missing_columns": missing,
             "unexpected_columns": extra, "duration_sec": round(secs, 4),
             "records_per_sec": round(len(out) / secs, 1) if secs > 0 else None}
    if not quiet:
        log.info("Batch done: %d ok, %d failed, %.3fs (%.0f records/s) -> %s", stats["succeeded"], failed, secs,
                 stats["records_per_sec"] or 0, output_path)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Batch churn scoring")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="predictions.csv")
    a = ap.parse_args()
    try:
        run_batch(a.input, a.output)
    except (ArtifactError, ValueError, FileNotFoundError) as e:
        log.error("Batch scoring aborted: %s", e)
        sys.exit(1)
