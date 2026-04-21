from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# -----------------------------
# Paths and configuration
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "insurance.csv"
REPORT_DIR = ROOT / "reports" / "classification"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "classification_models.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "classification_preprocessor.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET_COL = "smoker"
FEATURE_COLS = ["age", "bmi", "charges"]


# -----------------------------
# Data loading & preprocessing
# -----------------------------
def load_and_preprocess() -> tuple[pd.DataFrame, pd.Series, StandardScaler]:
    """Load raw data, clean it, and scale features."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH)
    
    # Basic cleaning
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    
    # Numeric features
    X = df[FEATURE_COLS].copy()
    
    # Target encoding (yes -> 1, no -> 0)
    y = (df[TARGET_COL] == "yes").astype(int)
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_df = pd.DataFrame(X_scaled, columns=FEATURE_COLS, index=X.index)
    
    return X_df, y, scaler


# -----------------------------
# Model definitions & Search Spaces
# -----------------------------
def get_search_configs() -> dict[str, dict[str, Any]]:
    """Define models and their respective hyperparameter search spaces."""
    return {
        "Decision Tree": {
            "model": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "params": {
                "max_depth": [3, 5, 10, 15, None],
                "min_samples_split": [2, 5, 10],
                "criterion": ["gini", "entropy"]
            }
        },
        "KNN": {
            "model": KNeighborsClassifier(),
            "params": {
                "n_neighbors": range(3, 15),
                "weights": ["uniform", "distance"],
                "p": [1, 2]
            }
        },
        "SVM": {
            "model": SVC(probability=True, random_state=RANDOM_STATE),
            "params": {
                "C": [0.1, 1, 10, 100],
                "gamma": ["scale", "auto", 0.1, 0.01],
                "kernel": ["rbf", "poly", "sigmoid"]
            }
        }
    }


def evaluate_classification(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute classification metrics."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-Score": f1_score(y_true, y_pred)
    }


def train_optimized(X_train, X_test, y_train, y_test):
    """Perform RandomizedSearchCV for each model and return best estimators."""
    configs = get_search_configs()
    results = []
    best_models = {}
    
    print("\n=== OPTIMIZED CLASSIFICATION TRAINING (RandomizedSearch) ===")
    for name, cfg in configs.items():
        print(f"\nOptimizing {name} ...")
        
        # Randomized Search
        search = RandomizedSearchCV(
            estimator=cfg["model"],
            param_distributions=cfg["params"],
            n_iter=10,
            cv=5,
            scoring="f1",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        
        print(f"  Best Params: {search.best_params_}")
        
        # Evaluation
        y_pred = best_model.predict(X_test)
        metrics = evaluate_classification(y_test, y_pred)
        metrics["Model"] = name
        results.append(metrics)
        best_models[name] = best_model
        
        print(f"  Accuracy: {metrics['Accuracy']:.4f}")
        print(f"  F1-Score: {metrics['F1-Score']:.4f}")
        
    return pd.DataFrame(results), best_models


# -----------------------------
# Visualizations
# -----------------------------
def save_confusion_matrices(trained_models, X_test, y_test, output_dir):
    """Save confusion matrix plots for each model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Non-Smoker', 'Smoker'], 
                    yticklabels=['Non-Smoker', 'Smoker'])
        plt.title(f"Confusion Matrix - {name}")
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        path = output_dir / f"cm_{name.lower().replace(' ', '_')}.png"
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Saved: {path}")


# -----------------------------
# Main
# -----------------------------
def main():
    sns.set_theme(style="whitegrid")
    
    # 1. Load and Preprocess
    print(f"Loading data from: {DATA_PATH}")
    X, y, scaler = load_and_preprocess()
    
    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    # 3. Train
    results_df, trained_models = train_optimized(X_train, X_test, y_train, y_test)
    
    # 4. Save
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    results_df.to_csv(REPORT_DIR / "model_performance.csv", index=False)
    joblib.dump(trained_models, MODEL_PATH)
    joblib.dump(scaler, PREPROCESSOR_PATH)
    
    print(f"\nModels saved to: {MODEL_PATH}")
    print(f"Preprocessor saved to: {PREPROCESSOR_PATH}")
    
    # 5. Visuals
    save_confusion_matrices(trained_models, X_test, y_test, REPORT_DIR)
    
    print("\n=== CLASSIFICATION PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()
