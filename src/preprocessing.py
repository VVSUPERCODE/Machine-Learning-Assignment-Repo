import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import config as C


def coerce_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless type coercion shared by training and serving. Missing columns become NaN."""
    out = pd.DataFrame(index=df.index)
    for c in C.NUMERIC_FEATURES:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for c in C.CATEGORICAL_FEATURES:
        if c in df:
            s = df[c].astype("object")
            out[c] = s.map(lambda v: v.strip() if isinstance(v, str) else v).where(s.notna(), np.nan)
        else:
            out[c] = np.nan
        out[c] = out[c].astype("object")
    return out[C.FEATURES]


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, C.NUMERIC_FEATURES), ("cat", cat, C.CATEGORICAL_FEATURES)],
                             verbose_feature_names_out=False)
