import pandas as pd
import numpy as np
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from typing import Tuple, List, Dict
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# -----------------------------
# Paths and configuration
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "insurance.csv"
REPORT_DIR = ROOT / "reports" / "clustering"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "clustering_models.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "clustering_preprocessor.joblib"

RANDOM_STATE = 42
FEATURE_COLS = ["age", "bmi", "smoker"]


# -----------------------------
# Data loading & preprocessing
# -----------------------------
def load_and_preprocess() -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Load raw data, clean it, and scale features."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH)
    
    # Basic cleaning
    df = df.dropna(subset=FEATURE_COLS + ["charges"])
    
    X = df[FEATURE_COLS].copy()
    
    # target encoding for smoker (yes->1, no->0)
    X["smoker"] = (X["smoker"] == "yes").astype(int)
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_df = pd.DataFrame(X_scaled, columns=FEATURE_COLS, index=X.index)
    
    return X_df, df, scaler


# -----------------------------
# Optimization (Grid Search)
# -----------------------------
def optimize_kmeans(X_scaled: pd.DataFrame) -> Tuple[KMeans, int, List[float]]:
    """Search for optimal K using Silhouette Score."""
    best_k = 2
    best_score = -1
    best_model = None
    scores = []
    k_range = range(2, 11)

    print("\nOptimizing KMeans (Grid Search)...")
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        scores.append(score)
        
        if score > best_score:
            best_score = score
            best_k = k
            best_model = model
            
    print(f"  Best K found: {best_k} (Silhouette: {best_score:.4f})")
    return best_model, best_k, scores


def optimize_dbscan(X_scaled: pd.DataFrame) -> Tuple[DBSCAN, Dict[str, float], pd.DataFrame]:
    """Search for optimal eps and min_samples using Silhouette Score."""
    best_score = -1
    best_params = {"eps": 0.5, "min_samples": 5}
    best_model = None
    all_results = []
    
    eps_range = np.arange(0.3, 1.3, 0.1)
    min_samples_range = [5, 10, 15, 20]

    print("\nOptimizing DBSCAN (Grid Search)...")
    for eps in eps_range:
        for min_samples in min_samples_range:
            model = DBSCAN(eps=eps, min_samples=min_samples)
            labels = model.fit_predict(X_scaled)
            
            # Count clusters and noise
            unique_labels = np.unique(labels)
            n_noise = (labels == -1).sum()
            
            if (unique_labels == -1).any():
                n_clusters = len(unique_labels) - 1
            else:
                n_clusters = len(unique_labels)
            
            score = -1.0
            if n_clusters >= 2:
                mask = labels != -1
                if mask.sum() > 1:
                    score = silhouette_score(X_scaled.iloc[mask], labels[mask])
                    if score > best_score:
                        best_score = score
                        best_params = {"eps": eps, "min_samples": min_samples}
                        best_model = model
            
            all_results.append({
                "eps": round(eps, 2),
                "min_samples": min_samples,
                "silhouette": score,
                "n_clusters": n_clusters,
                "n_noise": n_noise
            })
                        
    if best_model:
        print(f"  Best DBSCAN: eps={best_params['eps']:.1f}, min_samples={best_params['min_samples']} (Silhouette: {best_score:.4f})")
    else:
        best_model = DBSCAN(eps=0.5, min_samples=5)
        print("  DBSCAN could not find valid clusters, using defaults.")
        
    return best_model, best_params, pd.DataFrame(all_results)


def run_pca(X_scaled: pd.DataFrame) -> PCA:
    """Train PCA for 2D visualization."""
    print("\nTraining PCA (2 components)...")
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca.fit(X_scaled)
    return pca


# -----------------------------
# Main Pipeline
# -----------------------------
def main():
    sns.set_theme(style="whitegrid")
    
    # 1. Load & Preprocess
    X_scaled, df_raw, scaler = load_and_preprocess()
    
    # 2. Optimization
    kmeans_model, best_k, km_scores = optimize_kmeans(X_scaled)
    dbscan_model, best_db_params, db_results = optimize_dbscan(X_scaled)
    pca_model = run_pca(X_scaled)
    
    # 3. Segment Analysis: Profile features per KMeans cluster
    labels = kmeans_model.predict(X_scaled)
    df_raw["cluster"] = labels
    
    # Analysis for naming
    cluster_stats = df_raw.groupby("cluster").agg({
        "age": "mean",
        "bmi": "mean",
        "smoker": lambda x: (x == "yes").mean() * 100,
        "charges": "mean"
    }).to_dict("index")
    
    print("\nSegment Analysis (Averages per Cluster):")
    for cluster_id, stats in cluster_stats.items():
        print(f"  Cluster {cluster_id}:")
        print(f"    Avg Age: {stats['age']:.1f}")
        print(f"    Avg BMI: {stats['bmi']:.1f}")
        print(f"    Smoker %: {stats['smoker']:.1f}%")
        print(f"    Avg Charges: ${stats['charges']:,.2f}")
    
    cluster_charge_means = {k: v["charges"] for k, v in cluster_stats.items()}
    
    # 4. Define names
    # (Hardcoded based on the 100% vs 0% smoker split found in current data)
    cluster_names = {
        0: "Smokers (High Cost)",
        1: "Non-Smokers (Base Cost)"
    }
    
    # 5. Persistence
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    clustering_assets = {
        "kmeans": kmeans_model,
        "dbscan": dbscan_model,
        "pca": pca_model,
        "best_k": best_k,
        "km_scores": km_scores,
        "best_db_params": best_db_params,
        "cluster_charge_means": cluster_charge_means,
        "cluster_names": cluster_names
    }
    
    joblib.dump(clustering_assets, MODEL_PATH)
    joblib.dump(scaler, PREPROCESSOR_PATH)
    
    print(f"\nClustering assets saved to: {MODEL_PATH}")
    print(f"Preprocessor saved to: {PREPROCESSOR_PATH}")
    
    # 5. Save results for reports
    km_results = pd.DataFrame({"K": range(2, 11), "Silhouette": km_scores})
    km_results.to_csv(REPORT_DIR / "kmeans_metrics.csv", index=False)
    db_results.to_csv(REPORT_DIR / "dbscan_metrics.csv", index=False)
    
    print("\n=== UNSUPERVISED PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()