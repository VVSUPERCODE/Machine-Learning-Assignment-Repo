import io

import pandas as pd
from fastapi.testclient import TestClient

from config import config as C


def test_health_and_root(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] and h["model_version"]
    assert "endpoints" in client.get("/").json()


def test_valid_prediction(client, good):
    r = client.post("/predict", json=good)
    assert r.status_code == 200
    b = r.json()
    assert b["record_id"] == "t-1" and b["prediction"] in ("Churn", "No Churn")
    assert 0 <= b["churn_probability"] <= 1 and b["risk_category"] in ("Low", "Medium", "High")
    assert "threshold" in b and "not a guaranteed outcome" in b["note"]


def test_customer_id_not_required(client, good):
    g = {k: v for k, v in good.items() if k != "record_id"}
    assert client.post("/predict", json=g).status_code == 200


def test_invalid_payloads_rejected(client, good):
    assert client.post("/predict", json={k: v for k, v in good.items() if k != "Contract"}).status_code == 422
    assert client.post("/predict", json={**good, "tenure": "abc"}).status_code == 422
    assert client.post("/predict", json={**good, "MonthlyCharges": -1}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", content="{bad", headers={"Content-Type": "application/json"}).status_code == 422


def test_unknown_category_and_null_total(client, good):
    r = client.post("/predict", json={**good, "Contract": "Lifetime", "TotalCharges": None})
    assert r.status_code == 200
    assert any("unseen" in w for w in r.json()["warnings"])


def test_batch_endpoint(client, good):
    r = client.post("/predict/batch", json={"records": [good, {**good, "tenure": 60, "Contract": "Two year"}]})
    assert r.status_code == 200 and r.json()["count"] == 2
    assert client.post("/predict/batch", json={"records": []}).status_code == 422


def test_file_endpoint(client, test_df):
    buf = io.StringIO()
    test_df.drop(columns=[C.TARGET]).head(20).to_csv(buf, index=False)
    r = client.post("/predict/file", files={"file": ("x.csv", buf.getvalue(), "text/csv")})
    assert r.status_code == 200 and r.headers["X-Records-Failed"] == "0"
    out = pd.read_csv(io.StringIO(r.text))
    assert len(out) == 20 and "churn_probability" in out
    assert client.post("/predict/file", files={"file": ("x.csv", "a,b\n1,2\n", "text/csv")}).status_code == 400


def test_scoring_failure_returns_500_without_fabricating(client, good, monkeypatch):
    def boom(df):
        raise RuntimeError("boom")
    monkeypatch.setattr(client.app.state.predictor, "predict_frame", boom)
    r = client.post("/predict", json=good)
    assert r.status_code == 500 and "prediction" not in r.json()
    assert client.get("/metrics").json()["failed_predictions"] >= 1


def test_missing_artifacts_degrade_gracefully(monkeypatch, tmp_path, good):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    from serving.app import app
    with TestClient(app) as c:
        h = c.get("/health")
        assert h.status_code == 503 and h.json()["model_loaded"] is False
        assert c.post("/predict", json=good).status_code == 503
