import pandas as pd
import pytest

from config import config as C
from serving.predict_batch import run_batch


def test_batch_preserves_ids_and_counts(tmp_path, test_df):
    src = test_df.drop(columns=[C.TARGET]).head(50)
    src.to_csv(tmp_path / "in.csv", index=False)
    stats = run_batch(tmp_path / "in.csv", tmp_path / "out.csv", quiet=True)
    out = pd.read_csv(tmp_path / "out.csv")
    assert stats["records"] == 50 and stats["succeeded"] == 50 and stats["failed"] == 0
    assert out["record_id"].tolist() == src[C.ID_COL].tolist()
    assert out["churn_probability"].between(0, 1).all()
    assert stats["records_per_sec"] > 0


def test_batch_handles_bad_rows_missing_and_extra_columns(tmp_path, test_df):
    src = test_df.drop(columns=[C.TARGET, "Contract"]).head(10).astype({"tenure": object})
    src.loc[src.index[0], "tenure"] = "abc"
    src["junk"] = 1
    src.to_csv(tmp_path / "in.csv", index=False)
    stats = run_batch(tmp_path / "in.csv", tmp_path / "out.csv", quiet=True)
    assert stats["failed"] == 1 and stats["succeeded"] == 9
    assert stats["missing_columns"] == ["Contract"] and stats["unexpected_columns"] == ["junk"]


def test_batch_rejects_irrelevant_file(tmp_path):
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "in.csv", index=False)
    with pytest.raises(ValueError):
        run_batch(tmp_path / "in.csv", tmp_path / "out.csv", quiet=True)
