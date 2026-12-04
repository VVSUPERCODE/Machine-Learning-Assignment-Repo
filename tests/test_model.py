import shutil

import pytest

from config import config as C
from serving.predict import ArtifactError, Predictor
from src.utils import load_json


def test_artifacts_exist_and_metadata_complete():
    for f in ["model.joblib", "preprocessor.joblib", "feature_columns.json", "metadata.json", "threshold.json"]:
        assert (C.ARTIFACTS / f).exists(), f
    meta = load_json(C.ARTIFACTS / "metadata.json")
    for k in ["model_name", "trained_at", "dataset", "features", "target", "training_config", "threshold",
              "model_version", "validation_metrics", "test_metrics"]:
        assert k in meta


def test_model_beats_prevalence_baseline():
    m = load_json(C.ARTIFACTS / "metadata.json")["test_metrics"]
    assert m["pr_auc"] > m["positive_rate"] + 0.2
    assert m["roc_auc"] > 0.7


def test_missing_artifact_raises(tmp_path):
    with pytest.raises(ArtifactError, match="Missing artifact"):
        Predictor(tmp_path)


def test_corrupted_artifact_raises(tmp_path):
    shutil.copytree(C.ARTIFACTS, tmp_path / "a")
    (tmp_path / "a" / "model.joblib").write_bytes(b"not a model")
    with pytest.raises(ArtifactError, match="Corrupted"):
        Predictor(tmp_path / "a")


def test_single_record_inference(predictor, good):
    r = predictor.predict_one(good)
    assert r["status"] == "ok" and r["prediction"] in ("Churn", "No Churn")
    assert 0 <= r["churn_probability"] <= 1
    assert r["risk_category"] in ("Low", "Medium", "High")
    assert (r["prediction"] == "Churn") == (r["risk_category"] == "High")


def test_unseen_category_scored_with_warning(predictor, good):
    r = predictor.predict_one({**good, "PaymentMethod": "Crypto"})
    assert r["status"] == "ok" and "unseen category in PaymentMethod" in r["warnings"]


def test_invalid_rows_not_fabricated(predictor, good):
    r = predictor.predict_one({**good, "tenure": "abc"})
    assert r["status"] == "error" and r["prediction"] is None
