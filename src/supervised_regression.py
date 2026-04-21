from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


# -----------------------------
# Paths and configuration
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "insurance_preprocessed.csv"
REPORT_DIR = ROOT / "reports" / "regression"
MODEL_PATH = ROOT / "models" / "regression_model.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET_COL = "charges"
FEATURE_COLS = [
    "age",
    "bmi",
    "children",
    "sex_female",
    "sex_male",
    "smoker_no",
    "smoker_yes",
    "region_northeast",
    "region_northwest",
    "region_southeast",
    "region_southwest",
]


# -----------------------------
# Data loading & splitting
# -----------------------------
def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the preprocessed CSV file."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X from target vector y."""
    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return X, y


def train_test_split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform an 80/20 train-test split with a fixed random state."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test


# -----------------------------
# Model definitions
# -----------------------------
def get_models() -> dict[str, Any]:
    """Return a dictionary of regression models to evaluate."""
    return {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
    }


# -----------------------------
# Training & evaluation
# -----------------------------
def evaluate_model(
    y_true: pd.Series, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute R², RMSE, and MAE for a set of predictions."""
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def train_and_evaluate(
    models: dict[str, Any],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, np.ndarray]]:
    """
    Train each model, evaluate on the test set, and return:
      - results_df: DataFrame with metrics for every model
      - trained_models: dict mapping model name -> fitted model
      - predictions: dict mapping model name -> test-set predictions
    """
    rows: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}

    print("\n=== MODEL TRAINING & EVALUATION ===")
    for name, model in models.items():
        print(f"\nTraining {name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = evaluate_model(y_test, y_pred)
        metrics["Model"] = name
        rows.append(metrics)

        trained_models[name] = model
        predictions[name] = y_pred

        print(f"  R²   = {metrics['R2']:.4f}")
        print(f"  RMSE = {metrics['RMSE']:.2f}")
        print(f"  MAE  = {metrics['MAE']:.2f}")

    results_df = pd.DataFrame(rows)[["Model", "R2", "RMSE", "MAE"]]
    return results_df, trained_models, predictions


def select_best_model(
    results_df: pd.DataFrame,
    trained_models: dict[str, Any],
) -> tuple[str, Any]:
    """Select the best model by highest R² score."""
    best_idx = results_df["R2"].idxmax()
    best_name = results_df.loc[best_idx, "Model"]
    best_model = trained_models[best_name]

    print(f"\n[BEST] {best_name}  (R2 = {results_df.loc[best_idx, 'R2']:.4f})")
    return best_name, best_model


# -----------------------------
# Saving outputs
# -----------------------------
def save_metrics(results_df: pd.DataFrame, output_dir: Path) -> None:
    """Save the model comparison table to CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "model_performance.csv"
    results_df.to_csv(path, index=False)
    print(f"Metrics saved to: {path}")


def save_model(model: Any, model_path: Path) -> None:
    """Persist the best model to disk with joblib."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")


# -----------------------------
# Visualisations
# -----------------------------
def plot_actual_vs_predicted(
    y_test: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    output_dir: Path,
) -> None:
    """Scatter plot of actual vs. predicted charges with a perfect-prediction line."""
    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(y_test, y_pred, alpha=0.5, edgecolors="k", linewidths=0.3, s=40)

    # Perfect-prediction diagonal
    lo = min(y_test.min(), y_pred.min())
    hi = max(y_test.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], color="red", linewidth=2, linestyle="--", label="Perfect prediction")

    ax.set_title(f"Actual vs. Predicted Charges — {model_name}", fontsize=14)
    ax.set_xlabel("Actual Charges ($)", fontsize=12)
    ax.set_ylabel("Predicted Charges ($)", fontsize=12)
    ax.legend(fontsize=11)

    plt.tight_layout()
    path = output_dir / "actual_vs_predicted.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to: {path}")


def plot_feature_importance(
    model: Any,
    feature_names: list[str],
    model_name: str,
    output_dir: Path,
    top_n: int = 15,
) -> None:
    """Bar chart of the top feature importances for a tree-based model."""
    importances: np.ndarray = model.feature_importances_
    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="viridis",
        legend=False,
        ax=ax,
    )

    ax.set_title(f"Feature Importance — {model_name}", fontsize=14)
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_ylabel("")

    plt.tight_layout()
    path = output_dir / "feature_importance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to: {path}")


# -----------------------------
# Main pipeline
# -----------------------------
def main() -> None:
    sns.set_theme(style="whitegrid")

    # 1. Load data
    print(f"Loading dataset from: {DATA_PATH}")
    df = load_dataset(DATA_PATH)
    print(f"Dataset shape: {df.shape}")

    # 2. Split features / target
    X, y = split_features_target(df)
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target shape:         {y.shape}")

    # 3. Train-test split
    X_train, X_test, y_train, y_test = train_test_split_data(X, y)
    print(f"\nTrain size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

    # 4. Train & evaluate models
    models = get_models()
    results_df, trained_models, predictions = train_and_evaluate(
        models, X_train, X_test, y_train, y_test
    )

    # 5. Select best model
    best_name, best_model = select_best_model(results_df, trained_models)

    # 6. Save results
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    save_metrics(results_df, REPORT_DIR)
    save_model(best_model, MODEL_PATH)

    # 7. Visualisations
    plot_actual_vs_predicted(y_test, predictions[best_name], best_name, REPORT_DIR)

    # Feature importance for the best tree-based model
    # Prefer the best overall model if tree-based, otherwise fall back
    tree_based = {
        n: m for n, m in trained_models.items()
        if hasattr(m, "feature_importances_")
    }
    if tree_based:
        if best_name in tree_based:
            fi_name, fi_model = best_name, best_model
        else:
            # Use the tree-based model with the highest R²
            fi_name = max(
                tree_based,
                key=lambda n: results_df.loc[results_df["Model"] == n, "R2"].values[0],
            )
            fi_model = tree_based[fi_name]
        plot_feature_importance(fi_model, FEATURE_COLS, fi_name, REPORT_DIR)

    print("\n=== REGRESSION PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()
