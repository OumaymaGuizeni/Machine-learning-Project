from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score


# -----------------------------
# Paths and configuration
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "insurance_preprocessed.csv"
REPORTS_DIR = ROOT / "reports" / "clustering_fixed"

RANDOM_STATE = 42
TARGET_COL = "charges"

# Fixed feature set: only the most relevant clustering variables
FEATURE_COLS = [
    "age",
    "bmi",
    "smoker_yes",
]


# -----------------------------
# Utilities
# -----------------------------
def ensure_reports_dir() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(filename: str) -> None:
    out_path = REPORTS_DIR / filename
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved plot: {out_path}")


def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    return pd.read_csv(csv_path)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    expected = FEATURE_COLS + [TARGET_COL, "children"]
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return X, y


# -----------------------------
# K-Means
# -----------------------------
def evaluate_kmeans_k_range(
    X: pd.DataFrame,
    k_values: range = range(2, 8),
) -> pd.DataFrame:
    rows = []

    print("\n=== K-MEANS: K SEARCH ===")
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(X)

        inertia = model.inertia_
        sil = silhouette_score(X, labels)

        rows.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": sil,
        })

        print(f"K={k:<2} | inertia={inertia:.2f} | silhouette={sil:.4f}")

    results = pd.DataFrame(rows)
    results.to_csv(REPORTS_DIR / "kmeans_k_search.csv", index=False)
    print(f"Saved table: {REPORTS_DIR / 'kmeans_k_search.csv'}")
    return results


def plot_elbow_curve(results: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(results["k"], results["inertia"], marker="o")
    plt.title("Elbow Curve (age, bmi, smoker_yes)")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    save_figure("elbow_curve.png")
    plt.show()


def plot_silhouette_curve(results: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(results["k"], results["silhouette_score"], marker="o")
    plt.title("Silhouette Score vs K (age, bmi, smoker_yes)")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    save_figure("silhouette_score.png")
    plt.show()


def run_kmeans(X: pd.DataFrame, n_clusters: int) -> tuple[KMeans, np.ndarray]:
    model = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(X)
    return model, labels


def analyze_kmeans_clusters(
    original_df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_km = original_df.copy()
    df_km["cluster_kmeans"] = labels

    analysis_df = X.copy()
    analysis_df["charges"] = y.values
    analysis_df["children"] = original_df["children"].values
    analysis_df["cluster_kmeans"] = labels

    summary = (
        analysis_df.groupby("cluster_kmeans")
        .agg(
            cluster_size=("cluster_kmeans", "size"),
            mean_age=("age", "mean"),
            mean_bmi=("bmi", "mean"),
            mean_children=("children", "mean"),
            smoker_ratio=("smoker_yes", "mean"),
            average_charges=("charges", "mean"),
        )
        .sort_index()
        .reset_index()
    )

    print("\n=== K-MEANS: CLUSTER SUMMARY ===")
    print(summary)

    df_km.to_csv(REPORTS_DIR / "dataset_with_kmeans_clusters.csv", index=False)
    summary.to_csv(REPORTS_DIR / "kmeans_cluster_summary.csv", index=False)

    print(f"Saved table: {REPORTS_DIR / 'dataset_with_kmeans_clusters.csv'}")
    print(f"Saved table: {REPORTS_DIR / 'kmeans_cluster_summary.csv'}")

    return df_km, summary


def plot_kmeans_clusters(df_km: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df_km,
        x="age",
        y="bmi",
        hue="cluster_kmeans",
        palette="tab10",
        alpha=0.8,
    )
    plt.title("K-Means Clusters (age vs bmi)")
    plt.xlabel("age (standardized)")
    plt.ylabel("bmi (standardized)")
    plt.legend(title="Cluster")
    save_figure("kmeans_age_bmi_clusters.png")
    plt.show()


def plot_kmeans_average_charges(summary: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.barplot(data=summary, x="cluster_kmeans", y="average_charges")
    plt.title("Average Charges per K-Means Cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Average Charges")
    save_figure("kmeans_average_charges.png")
    plt.show()


# -----------------------------
# DBSCAN
# -----------------------------
def run_dbscan(X: pd.DataFrame, eps: float = 0.7, min_samples: int = 15) -> tuple[DBSCAN, np.ndarray]:
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    return model, labels


def analyze_dbscan_clusters(
    original_df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_db = original_df.copy()
    df_db["cluster_dbscan"] = labels

    analysis_df = X.copy()
    analysis_df["charges"] = y.values
    analysis_df["children"] = original_df["children"].values
    analysis_df["cluster_dbscan"] = labels

    unique_labels = sorted(analysis_df["cluster_dbscan"].unique())
    n_noise = int((analysis_df["cluster_dbscan"] == -1).sum())
    noise_pct = n_noise / len(analysis_df) * 100
    n_clusters = len([lab for lab in unique_labels if lab != -1])

    print("\n=== DBSCAN: OVERVIEW ===")
    print(f"Detected clusters (excluding noise): {n_clusters}")
    print(f"Noise points: {n_noise}")
    print(f"Noise percentage: {noise_pct:.2f}%")

    summary = (
        analysis_df.groupby("cluster_dbscan")
        .agg(
            cluster_size=("cluster_dbscan", "size"),
            mean_age=("age", "mean"),
            mean_bmi=("bmi", "mean"),
            mean_children=("children", "mean"),
            smoker_ratio=("smoker_yes", "mean"),
            average_charges=("charges", "mean"),
        )
        .sort_index()
        .reset_index()
    )

    print("\n=== DBSCAN: CLUSTER SUMMARY ===")
    print(summary)

    if (-1 in summary["cluster_dbscan"].values):
        noise_avg = summary.loc[summary["cluster_dbscan"] == -1, "average_charges"].iloc[0]
        print(f"\nAverage charges for noise points: {noise_avg:.2f}")

    df_db.to_csv(REPORTS_DIR / "dataset_with_dbscan_clusters.csv", index=False)
    summary.to_csv(REPORTS_DIR / "dbscan_cluster_summary.csv", index=False)

    print(f"Saved table: {REPORTS_DIR / 'dataset_with_dbscan_clusters.csv'}")
    print(f"Saved table: {REPORTS_DIR / 'dbscan_cluster_summary.csv'}")

    return df_db, summary


def plot_dbscan_clusters(df_db: pd.DataFrame) -> None:
    plt.figure(figsize=(9, 6))

    clustered = df_db[df_db["cluster_dbscan"] != -1]
    noise = df_db[df_db["cluster_dbscan"] == -1]

    if not clustered.empty:
        sns.scatterplot(
            data=clustered,
            x="age",
            y="bmi",
            hue="cluster_dbscan",
            palette="tab20",
            alpha=0.8,
        )

    if not noise.empty:
        plt.scatter(
            noise["age"],
            noise["bmi"],
            c="black",
            marker="x",
            s=45,
            label="Noise (-1)",
        )

    plt.title("DBSCAN Clusters (age vs bmi)")
    plt.xlabel("age (standardized)")
    plt.ylabel("bmi (standardized)")
    plt.legend(title="DBSCAN Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
    save_figure("dbscan_age_bmi_clusters.png")
    plt.show()


def plot_dbscan_charges_boxplot(df_db: pd.DataFrame) -> None:
    plot_df = df_db.copy()
    plot_df["cluster_dbscan"] = plot_df["cluster_dbscan"].astype(str)

    plt.figure(figsize=(12, 6))
    sns.boxplot(data=plot_df, x="cluster_dbscan", y="charges")
    plt.title("Charges Distribution by DBSCAN Cluster")
    plt.xlabel("DBSCAN Cluster")
    plt.ylabel("Charges")
    plt.xticks(rotation=45)
    save_figure("dbscan_charges_boxplot.png")
    plt.show()


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    sns.set_theme(style="whitegrid")
    ensure_reports_dir()

    print(f"Loading dataset from: {DATA_PATH}")
    df = load_dataset(DATA_PATH)
    print(f"Dataset shape: {df.shape}")

    X, y = split_features_target(df)
    print(f"Feature matrix shape: {X.shape}")
    print(f"Features used for clustering: {FEATURE_COLS}")
    print(f"Target shape: {y.shape}")

    # K-Means
    k_results = evaluate_kmeans_k_range(X, range(2, 8))
    plot_elbow_curve(k_results)
    plot_silhouette_curve(k_results)

    best_k = int(k_results.loc[k_results["silhouette_score"].idxmax(), "k"])
    print(f"\nBest K by silhouette score: {best_k}")

    _, kmeans_labels = run_kmeans(X, n_clusters=best_k)
    df_km, kmeans_summary = analyze_kmeans_clusters(df, X, y, kmeans_labels)
    plot_kmeans_clusters(df_km)
    plot_kmeans_average_charges(kmeans_summary)

    # DBSCAN
    eps = 0.7
    min_samples = 15
    print(f"\nRunning DBSCAN with eps={eps}, min_samples={min_samples}")

    _, dbscan_labels = run_dbscan(X, eps=eps, min_samples=min_samples)
    df_db, dbscan_summary = analyze_dbscan_clusters(df, X, y, dbscan_labels)
    plot_dbscan_clusters(df_db)
    plot_dbscan_charges_boxplot(df_db)

    print(f"\nAll clustering reports saved in: {REPORTS_DIR}")
    print("Clustering analysis completed.")


if __name__ == "__main__":
    main()