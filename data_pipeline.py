import io

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from config import config as C
from src.utils import get_logger, save_json, utc_now

log = get_logger("data_pipeline")


def generate_synthetic(n: int = C.EXPECTED_ROWS, seed: int = C.SEED) -> pd.DataFrame:
    """SYNTHETIC fallback with Telco-like schema. Never real customer data."""
    rng = np.random.default_rng(seed)
    pick = lambda opts, p=None: rng.choice(opts, n, p=p)
    tenure = rng.integers(0, 73, n)
    internet = pick(["DSL", "Fiber optic", "No"], [0.34, 0.44, 0.22])
    monthly = np.round(np.where(internet == "No", 20, np.where(internet == "DSL", 45, 80))
                       + rng.normal(0, 8, n), 2).clip(18, 120)
    addon = lambda: np.where(internet == "No", "No internet service", pick(["Yes", "No"]))
    df = pd.DataFrame({
        C.ID_COL: [f"SYN-{i:05d}" for i in range(n)],
        "gender": pick(["Male", "Female"]),
        "SeniorCitizen": rng.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner": pick(["Yes", "No"]), "Dependents": pick(["Yes", "No"], [0.3, 0.7]),
        "tenure": tenure,
        "PhoneService": pick(["Yes", "No"], [0.9, 0.1]),
        "MultipleLines": pick(["Yes", "No", "No phone service"], [0.4, 0.5, 0.1]),
        "InternetService": internet,
        "OnlineSecurity": addon(), "OnlineBackup": addon(), "DeviceProtection": addon(),
        "TechSupport": addon(), "StreamingTV": addon(), "StreamingMovies": addon(),
        "Contract": pick(["Month-to-month", "One year", "Two year"], [0.55, 0.21, 0.24]),
        "PaperlessBilling": pick(["Yes", "No"], [0.6, 0.4]),
        "PaymentMethod": pick(["Electronic check", "Mailed check", "Bank transfer (automatic)",
                               "Credit card (automatic)"]),
        "MonthlyCharges": monthly,
    })
    total = np.round(monthly * tenure + rng.normal(0, 20, n), 2).clip(0)
    df["TotalCharges"] = np.where(tenure == 0, " ", total.astype(str))
    z = (-0.6 + 1.3 * (df.Contract == "Month-to-month") - 0.04 * tenure + 0.012 * (monthly - 65)
         + 0.4 * (df.InternetService == "Fiber optic") + 0.3 * (df.PaymentMethod == "Electronic check")
         - 0.5 * (df.TechSupport == "Yes"))
    df[C.TARGET] = np.where(rng.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No")
    return df


def validate_schema(df: pd.DataFrame, check_rows: bool = True) -> None:
    missing = [c for c in C.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if check_rows and len(df) < 1000:
        raise ValueError(f"Too few records: {len(df)}")
    bad = set(df[C.TARGET].dropna().astype(str).str.strip().unique()) - {"Yes", "No", "0", "1"}
    if bad:
        raise ValueError(f"Unexpected target values: {bad}")


def download_raw(force: bool = False) -> pd.DataFrame:
    if C.RAW_FILE.exists() and not force:
        df = pd.read_csv(C.RAW_FILE)
        validate_schema(df)
        log.info("Loaded cached raw data: %s rows", len(df))
        return df
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    for url in C.DATA_URLS:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            validate_schema(df)
            df.to_csv(C.RAW_FILE, index=False)
            save_json({"source": "real", "url": url, "rows": len(df), "downloaded_at": utc_now(),
                       "synthetic": False}, C.RAW_SOURCE_FILE)
            log.info("Downloaded real dataset (%s rows) from %s", len(df), url)
            return df
        except Exception as e:  # noqa: BLE001
            log.warning("Download failed for %s: %s", url, e)
    log.warning("ALL DOWNLOADS FAILED - using SYNTHETIC fallback data. Results are NOT real customer data.")
    df = generate_synthetic()
    df.to_csv(C.RAW_FILE, index=False)
    save_json({"source": "synthetic_fallback", "rows": len(df), "generated_at": utc_now(),
               "synthetic": True}, C.RAW_SOURCE_FILE)
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Row-wise cleaning only (no statistics learned from data -> no leakage)."""
    report = {"rows_in": len(df)}
    df = df.copy()
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype("object").where(df[c].notna(), np.nan)
        df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace("", np.nan), errors="coerce")
    report["blank_total_charges"] = int(df["TotalCharges"].isna().sum())
    for c in ["tenure", "MonthlyCharges", "SeniorCitizen"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    report["duplicate_ids"] = int(df[C.ID_COL].duplicated().sum())
    df = df.drop_duplicates(subset=[C.ID_COL]).dropna(subset=[C.TARGET])
    df[C.TARGET] = df[C.TARGET].astype(str).str.strip().map({"Yes": 1, "No": 0, "1": 1, "0": 0})
    if df[C.TARGET].isna().any():
        raise ValueError("Target contains non-binary values")
    df[C.TARGET] = df[C.TARGET].astype(int)
    report["negative_numeric"] = int((df[["tenure", "MonthlyCharges"]] < 0).sum().sum())
    report["missing_by_column"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    report["rows_out"] = len(df)
    return df.reset_index(drop=True), report


def profile(df: pd.DataFrame) -> dict:
    y = df[C.TARGET]
    return {
        "rows": len(df), "columns": df.shape[1],
        "numeric_features": C.NUMERIC_FEATURES, "categorical_features": C.CATEGORICAL_FEATURES,
        "churn_rate": float(y.mean()), "class_counts": {"No Churn": int((y == 0).sum()), "Churn": int((y == 1).sum())},
        "numeric_summary": df[C.NUMERIC_FEATURES].describe().round(3).to_dict(),
        "categorical_cardinality": {c: int(df[c].nunique()) for c in C.CATEGORICAL_FEATURES},
    }


def split(df: pd.DataFrame):
    """Stratified 70/15/15 split, seed 42."""
    train, rest = train_test_split(df, test_size=C.VAL_SIZE + C.TEST_SIZE, stratify=df[C.TARGET],
                                   random_state=C.SEED)
    val, test = train_test_split(rest, test_size=C.TEST_SIZE / (C.VAL_SIZE + C.TEST_SIZE),
                                 stratify=rest[C.TARGET], random_state=C.SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def reference_stats(train: pd.DataFrame) -> dict:
    stats = {"created_at": utc_now(), "n": len(train), "numeric": {}, "categorical": {}}
    for c in C.NUMERIC_FEATURES:
        s = train[c].dropna()
        stats["numeric"][c] = {"mean": s.mean(), "std": s.std(), "min": s.min(), "max": s.max(),
                               "quantiles": s.quantile([.05, .25, .5, .75, .95]).tolist(),
                               "missing_rate": float(train[c].isna().mean())}
    for c in C.CATEGORICAL_FEATURES:
        stats["categorical"][c] = train[c].value_counts(normalize=True).round(5).to_dict()
    return stats


def prepare(force_download: bool = False) -> dict:
    raw = download_raw(force_download)
    validate_schema(raw)
    df, report = clean(raw)
    prof = profile(df)
    prof["cleaning_report"] = report
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    C.DATA_REFERENCE.mkdir(parents=True, exist_ok=True)
    train, val, test = split(df)
    df.to_csv(C.DATA_PROCESSED / "clean.csv", index=False)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(C.DATA_PROCESSED / f"{name}.csv", index=False)
    train[[C.ID_COL] + C.FEATURES].to_csv(C.DATA_REFERENCE / "reference.csv", index=False)
    prof["split_sizes"] = {"train": len(train), "val": len(val), "test": len(test)}
    prof["split_churn_rate"] = {k: float(p[C.TARGET].mean()) for k, p in
                                [("train", train), ("val", val), ("test", test)]}
    import json
    src = json.loads(C.RAW_SOURCE_FILE.read_text()) if C.RAW_SOURCE_FILE.exists() else {}
    prof["data_source"] = src
    save_json(prof, C.METRICS_DIR / "data_profile.json")
    save_json(reference_stats(train), C.MONITORING / "reference_stats.json")
    log.info("Prepared data: %s | churn rate %.3f | source=%s", prof["split_sizes"],
             prof["churn_rate"], src.get("source", "unknown"))
    return prof


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(C.DATA_PROCESSED / f"{name}.csv")


if __name__ == "__main__":
    prepare()
