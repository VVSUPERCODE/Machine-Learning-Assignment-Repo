from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import config as C
from src.preprocessing import coerce_features
from src.utils import get_logger, load_json

log = get_logger("predict", C.MONITORING_LOGS / "serving.log")
NON_NEGATIVE = ["tenure", "MonthlyCharges", "TotalCharges"]
ID_CANDIDATES = ["record_id", "customerID", "id"]


class ArtifactError(RuntimeError):
    """Raised when a model artifact is missing or cannot be loaded."""


def _load(path: Path, loader):
    if not path.exists():
        raise ArtifactError(f"Missing artifact: {path}")
    try:
        return loader(path)
    except Exception as e:  # noqa: BLE001
        raise ArtifactError(f"Corrupted or unreadable artifact {path}: {e}") from e


class Predictor:
    def __init__(self, artifact_dir: Path = C.ARTIFACTS):
        d = Path(artifact_dir)
        self.model = _load(d / "model.joblib", joblib.load)
        self.threshold = float(_load(d / "threshold.json", load_json)["threshold"])
        self.metadata = _load(d / "metadata.json", load_json)
        self.version = self.metadata.get("model_version", "unknown")
        self.model_name = self.metadata.get("model_name", "unknown")
        try:
            ohe = self.model.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
            self.known = {c: set(cats) for c, cats in zip(C.CATEGORICAL_FEATURES, ohe.categories_)}
        except Exception as e:  # noqa: BLE001
            raise ArtifactError(f"Model pipeline has unexpected structure: {e}") from e
        log.info("Loaded model %s v%s (threshold=%.3f)", self.model_name, self.version, self.threshold)

    def risk(self, p: float) -> str:
        if p >= self.threshold:
            return "High"
        return "Low" if p < min(C.RISK_LOW_MAX, self.threshold) else "Medium"

    def validate(self, df: pd.DataFrame) -> pd.Series:
        """Return per-row error strings ('' when valid). Missing values are allowed (imputed)."""
        err = pd.Series("", index=df.index, dtype=object)
        for c in C.NUMERIC_FEATURES:
            if c not in df:
                continue
            raw = df[c]
            num = pd.to_numeric(raw, errors="coerce")
            unparsable = raw.notna() & raw.astype(str).str.strip().ne("") & num.isna()
            err[unparsable] += f"{c}: not numeric; "
            if c in NON_NEGATIVE:
                err[num < 0] += f"{c}: negative; "
        if "SeniorCitizen" in df:
            sc = pd.to_numeric(df["SeniorCitizen"], errors="coerce")
            err[sc.notna() & ~sc.isin([0, 1])] += "SeniorCitizen: must be 0 or 1; "
        return err

    def warnings(self, X: pd.DataFrame) -> pd.Series:
        w = pd.Series("", index=X.index, dtype=object)
        for c, known in self.known.items():
            unseen = X[c].notna() & ~X[c].isin(known)
            w[unseen] += f"unseen category in {c}; "
        w[X[C.FEATURES].isna().any(axis=1)] += "missing values imputed; "
        return w

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized scoring. Invalid rows get status='error' and no prediction (no fabricated values)."""
        ids = next((df[c] for c in ID_CANDIDATES if c in df), pd.Series(df.index, index=df.index))
        err = self.validate(df)
        ok = err.eq("")
        out = pd.DataFrame({"record_id": ids.values}, index=df.index)
        out["prediction"] = None
        out["churn_probability"] = np.nan
        out["threshold"] = self.threshold
        out["risk_category"] = None
        out["status"] = np.where(ok, "ok", "error")
        out["error"] = err.str.rstrip("; ")
        out["warnings"] = ""
        if ok.any():
            X = coerce_features(df.loc[ok])
            p = self.model.predict_proba(X)[:, 1]
            out.loc[ok, "churn_probability"] = np.round(p, 4)
            out.loc[ok, "prediction"] = np.where(p >= self.threshold, "Churn", "No Churn")
            out.loc[ok, "risk_category"] = [self.risk(v) for v in p]
            out.loc[ok, "warnings"] = self.warnings(X).str.rstrip("; ").values
        return out.reset_index(drop=True)

    def predict_one(self, record: dict) -> dict:
        row = self.predict_frame(pd.DataFrame([record])).iloc[0]
        return row.to_dict()
