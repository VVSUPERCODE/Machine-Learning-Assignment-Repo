import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import config as C  # noqa: E402

GOOD = {
    "record_id": "t-1", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 89.1, "TotalCharges": 420.5,
}


@pytest.fixture(scope="session", autouse=True)
def artifacts():
    if not (C.ARTIFACTS / "model.joblib").exists():
        from src.train import main
        main(refresh_data=True)
    if not (C.DATA_REFERENCE / "reference.csv").exists():
        from src.data_pipeline import prepare
        prepare()


@pytest.fixture(scope="session")
def predictor():
    from serving.predict import Predictor
    return Predictor()


@pytest.fixture(scope="session")
def good():
    return dict(GOOD)


@pytest.fixture(scope="session")
def test_df():
    return pd.read_csv(C.DATA_PROCESSED / "test.csv")


@pytest.fixture()
def client():
    from serving.app import app
    with TestClient(app) as c:
        yield c
