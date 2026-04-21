from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler


# -----------------------------
# Column definitions
# -----------------------------
NUMERIC_FEATURES = ["age", "bmi", "children"]
CATEGORICAL_FEATURES = ["sex", "smoker", "region"]
TARGET_COL = "charges"

ScalerName = Literal["standard", "minmax"]


@dataclass(frozen=True)
class PreprocessConfig:
    numeric_features: Tuple[str, ...] = tuple(NUMERIC_FEATURES)
    categorical_features: Tuple[str, ...] = tuple(CATEGORICAL_FEATURES)
    target_col: str = TARGET_COL
    scaler: ScalerName = "standard"  # recommended for PCA/KMeans/DBSCAN


def _make_scaler(name: ScalerName) -> Union[StandardScaler, MinMaxScaler]:
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    raise ValueError(f"Unknown scaler: {name}")


def load_data(csv_path: str) -> pd.DataFrame:
    """Load the raw CSV file."""
    return pd.read_csv(csv_path)


def basic_cleaning(df: pd.DataFrame, cfg: Optional[PreprocessConfig] = None) -> pd.DataFrame:
    """
    Make the dataset sklearn-friendly:
      - Ensure required columns exist
      - Convert numerics to float (invalid -> NaN)
      - Convert categoricals to object dtype
      - Ensure missing categorical values are np.nan (NOT pd.NA) to avoid sklearn TypeError
      - Strip whitespace in strings
    """
    cfg = cfg or PreprocessConfig()

    required_cols = set(cfg.numeric_features) | set(cfg.categorical_features) | {cfg.target_col}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in CSV: {sorted(missing_cols)}")

    df = df.copy()

    # Numeric conversions
    for col in list(cfg.numeric_features) + [cfg.target_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Categorical cleanup: keep as object; strip; normalize missing to np.nan
    for col in cfg.categorical_features:
        df[col] = df[col].astype("object")

        # strip whitespace only for actual strings
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

        # normalize common "missing" tokens
        df[col] = df[col].replace(
            {"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan, "<NA>": np.nan}
        )

        # also replace pandas missing (pd.NA) with np.nan safely
        df[col] = df[col].where(df[col].notna(), np.nan)

    return df


def split_xy(df: pd.DataFrame, cfg: Optional[PreprocessConfig] = None):
    """
    For supervised prediction: drop rows where target (charges) is missing.
    Return X (features) and y (target).
    """
    cfg = cfg or PreprocessConfig()
    df = df.dropna(subset=[cfg.target_col]).copy()

    X = df[list(cfg.numeric_features) + list(cfg.categorical_features)].copy()
    y = df[cfg.target_col].copy()
    return X, y


def build_preprocessor(cfg: Optional[PreprocessConfig] = None) -> ColumnTransformer:
    """
    Preprocessing pipeline:
      - numeric: median imputer -> scaler
      - categorical: most_frequent imputer -> one-hot encode
    """
    cfg = cfg or PreprocessConfig()

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", _make_scaler(cfg.scaler)),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, list(cfg.numeric_features)),
            ("cat", categorical_pipe, list(cfg.categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def get_output_feature_names(preprocessor: ColumnTransformer) -> np.ndarray:
    """Return the output column names after transformation."""
    return preprocessor.get_feature_names_out()


def make_preprocessed_dataframe(
    preprocessor: ColumnTransformer,
    X: pd.DataFrame,
    y: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Transform X using a *fitted* preprocessor and return a DataFrame with feature names.
    Optionally append target y.
    """
    X_trans = preprocessor.transform(X)
    feature_names = get_output_feature_names(preprocessor)

    X_df = pd.DataFrame(X_trans, columns=feature_names, index=X.index)

    if y is not None:
        out = X_df.copy()
        out[TARGET_COL] = y.values
        return out

    return X_df