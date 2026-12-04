import numpy as np
import pandas as pd
import pytest

from config import config as C
from src.data_pipeline import clean, generate_synthetic, split, validate_schema
from src.preprocessing import build_preprocessor, coerce_features


@pytest.fixture(scope="module")
def raw():
    return generate_synthetic(1500)


def test_clean_handles_blank_total_charges(raw):
    assert (raw["TotalCharges"].str.strip() == "").any()
    df, rep = clean(raw)
    assert pd.api.types.is_float_dtype(df["TotalCharges"])
    assert df["TotalCharges"].isna().sum() == rep["blank_total_charges"] > 0
    assert set(df[C.TARGET].unique()) <= {0, 1}
    assert not df[C.ID_COL].duplicated().any()


def test_validate_schema_rejects_bad_input(raw):
    validate_schema(raw)
    with pytest.raises(ValueError):
        validate_schema(raw.drop(columns=["Contract"]))
    bad = raw.copy()
    bad.loc[0, C.TARGET] = "Maybe"
    with pytest.raises(ValueError):
        validate_schema(bad)


def test_split_integrity(raw):
    df, _ = clean(raw)
    tr, va, te = split(df)
    n = len(df)
    assert len(tr) + len(va) + len(te) == n
    assert abs(len(tr) / n - 0.70) < 0.01 and abs(len(va) / n - 0.15) < 0.01
    ids = [set(x[C.ID_COL]) for x in (tr, va, te)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    for part in (tr, va, te):
        assert abs(part[C.TARGET].mean() - df[C.TARGET].mean()) < 0.02
    tr2, _, _ = split(df)
    assert tr[C.ID_COL].tolist() == tr2[C.ID_COL].tolist()


def test_preprocessor_fitted_on_train_only(raw):
    df, _ = clean(raw)
    tr, va, _ = split(df)
    pre = build_preprocessor().fit(coerce_features(tr))
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    idx = C.NUMERIC_FEATURES.index("tenure")
    assert scaler.mean_[idx] == pytest.approx(tr["tenure"].mean())
    assert scaler.mean_[idx] != pytest.approx(df["tenure"].mean())
    out = pre.transform(coerce_features(va))
    assert out.shape[0] == len(va) and not np.isnan(out).any()


def test_unseen_category_and_missing_values_transform(raw):
    df, _ = clean(raw)
    pre = build_preprocessor().fit(coerce_features(df))
    new = df.head(3).copy()
    new["Contract"] = "Lifetime"
    new["TotalCharges"] = np.nan
    assert not np.isnan(pre.transform(coerce_features(new))).any()
