from __future__ import annotations

from pathlib import Path
import sys

import joblib

# Make imports work when running from project root: python src\quick_run.py
ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocess import (  # noqa: E402
    PreprocessConfig,
    load_data,
    basic_cleaning,
    split_xy,
    build_preprocessor,
    make_preprocessed_dataframe,
)


def main():
    cfg = PreprocessConfig(scaler="standard")

    # Paths
    raw_csv = ROOT / "data" / "raw" / "insurance.csv"  # change name if needed
    processed_dir = ROOT / "data" / "processed"
    processed_csv = processed_dir / "insurance_preprocessed.csv"
    models_dir = ROOT / "models"
    preprocessor_path = models_dir / "preprocessor.joblib"

    if not raw_csv.exists():
        raise FileNotFoundError(f"Raw CSV not found: {raw_csv}")

    # 1) Load
    df = load_data(str(raw_csv))
    print("Loaded dataset shape:", df.shape)
    print("\nMissing values per column (raw):")
    print(df.isna().sum())

    # 2) Basic cleaning
    df = basic_cleaning(df, cfg)
    print("\nDtypes after basic_cleaning():")
    print(df.dtypes)

    # 3) Split features/target (drop missing target rows)
    X, y = split_xy(df, cfg)
    print("\nAfter split_xy():")
    print("X shape:", X.shape, "| y shape:", y.shape)
    print("Missing in X (after cleaning, before imputation):")
    print(X.isna().sum())

    # 4) Build + fit preprocessor on X
    preprocessor = build_preprocessor(cfg)
    preprocessor.fit(X)

    # 5) Save fitted preprocessor
    models_dir.mkdir(exist_ok=True)
    joblib.dump(preprocessor, preprocessor_path)
    print(f"\nSaved preprocessor to: {preprocessor_path}")

    # 6) Create fully preprocessed DataFrame + save to CSV
    processed_dir.mkdir(parents=True, exist_ok=True)
    df_processed = make_preprocessed_dataframe(preprocessor, X, y)

    df_processed.to_csv(processed_csv, index=False)
    print(f"Saved preprocessed dataset to: {processed_csv}")

    # Quick verification output
    print("\nPreprocessed dataset preview:")
    print(df_processed.head())
    print("\nPreprocessed dataset shape:", df_processed.shape)


if __name__ == "__main__":
    main()