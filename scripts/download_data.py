import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_pipeline import download_raw, validate_schema  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download and validate the IBM Telco Churn dataset")
    ap.add_argument("--force", action="store_true")
    df = download_raw(ap.parse_args().force)
    validate_schema(df)
    print(f"OK: {len(df)} rows, {df.shape[1]} columns")
