"""
Insurance Cost Predictor — Streamlit Interface
================================================
Interactive dashboard to test trained regression models on new inputs,
compare model performance, and explore the training data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw" / "insurance.csv"
DATA_PROCESSED = ROOT / "data" / "processed" / "insurance_preprocessed.csv"
PREPROCESSOR_PATH = ROOT / "models" / "preprocessor.joblib"
MODEL_PATH = ROOT / "models" / "regression_model.joblib"
METRICS_PATH = ROOT / "reports" / "regression" / "model_performance.csv"

# Classification Paths
MODEL_CLASSIFICATION_PATH = ROOT / "models" / "classification_models.joblib"
PREPROCESSOR_CLASSIFICATION_PATH = ROOT / "models" / "classification_preprocessor.joblib"
METRICS_CLASSIFICATION_PATH = ROOT / "reports" / "classification" / "model_performance.csv"

# Clustering Paths
MODEL_CLUSTERING_PATH = ROOT / "models" / "clustering_models.joblib"
PREPROCESSOR_CLUSTERING_PATH = ROOT / "models" / "clustering_preprocessor.joblib"
METRICS_KMEANS_PATH = ROOT / "reports" / "clustering" / "kmeans_metrics.csv"
METRICS_DBSCAN_PATH = ROOT / "reports" / "clustering" / "dbscan_metrics.csv"
REPORT_DIR = ROOT / "reports"

RANDOM_STATE = 42


# ------------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Insurance Cost Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------
# Custom CSS
# ------------------------------------------------------------------
st.markdown("""
<style>
/* ── Import Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary: #0a0e1a;
    --bg-card: #111827;
    --bg-card-hover: #1a2238;
    --accent-blue: #3b82f6;
    --accent-cyan: #06b6d4;
    --accent-emerald: #10b981;
    --accent-violet: #8b5cf6;
    --accent-rose: #f43f5e;
    --accent-amber: #f59e0b;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --border-color: #1e293b;
    --gradient-blue: linear-gradient(135deg, #3b82f6, #06b6d4);
    --gradient-emerald: linear-gradient(135deg, #10b981, #06b6d4);
    --gradient-violet: linear-gradient(135deg, #8b5cf6, #3b82f6);
    --gradient-rose: linear-gradient(135deg, #f43f5e, #f59e0b);
}

/* ── Global ── */
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif !important;
}

/* ── Header banner ── */
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
    border: 1px solid #2d3a5c;
    border-radius: 16px;
    padding: 2.5rem 2rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(circle at 20% 50%, rgba(59,130,246,0.12) 0%, transparent 60%),
                radial-gradient(circle at 80% 50%, rgba(139,92,246,0.10) 0%, transparent 60%);
    pointer-events: none;
}
.hero-banner h1 {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #e2e8f0, #94a3b8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 .35rem;
    position: relative;
}
.hero-banner p {
    color: #94a3b8;
    font-size: .95rem;
    margin: 0;
    position: relative;
}

/* ── Metric cards ── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 1.5rem;
    text-align: center;
    transition: transform .2s, box-shadow .2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(0,0,0,.25);
}
.metric-label {
    font-size: .8rem;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: var(--text-secondary);
    margin-bottom: .4rem;
}
.metric-value {
    font-size: 1.85rem;
    font-weight: 700;
    margin: 0;
}
.metric-blue  .metric-value { color: var(--accent-blue); }
.metric-cyan  .metric-value { color: var(--accent-cyan); }
.metric-emerald .metric-value { color: var(--accent-emerald); }
.metric-violet .metric-value { color: var(--accent-violet); }
.metric-rose   .metric-value { color: var(--accent-rose); }
.metric-amber  .metric-value { color: var(--accent-amber); }

/* ── Prediction result box ── */
.prediction-box {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    border: 1px solid rgba(59,130,246,.35);
    border-radius: 16px;
    padding: 2.5rem 1.5rem;
    text-align: center;
    margin: 1rem 0;
    position: relative;
    overflow: hidden;
}
.prediction-box::before {
    content: '';
    position: absolute;
    inset: -1px;
    border-radius: 16px;
    padding: 1px;
    background: linear-gradient(135deg, rgba(59,130,246,.4), rgba(139,92,246,.4));
    -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
    -webkit-mask-composite: xor;
    mask-composite: exclude;
    pointer-events: none;
}
.prediction-label {
    font-size: .85rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: var(--text-secondary);
    margin-bottom: .5rem;
}
.prediction-amount {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #3b82f6, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* ── Section cards ── */
.section-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 1.6rem;
    margin-bottom: 1rem;
}
.section-card h3 {
    color: var(--text-primary);
    font-weight: 600;
    margin-top: 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0d1321 !important;
    border-right: 1px solid var(--border-color) !important;
}

/* ── Tab styling ── */
.stTabs [data-baseweb="tab-list"] {
    gap: .5rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-weight: 500;
}

/* ── Table styling in dark mode ── */
.stDataFrame { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Caching helpers
# ------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_preprocessor() -> ColumnTransformer:
    """Load the fitted sklearn ColumnTransformer."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(PREPROCESSOR_PATH)


@st.cache_resource(show_spinner=False)
def load_best_model() -> Any:
    """Load the best saved regression model."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_raw_data() -> pd.DataFrame:
    """Load the raw insurance dataset for exploration."""
    return pd.read_csv(DATA_RAW)


@st.cache_data(show_spinner=False)
def load_processed_data() -> pd.DataFrame:
    """Load the preprocessed insurance dataset."""
    return pd.read_csv(DATA_PROCESSED)


@st.cache_data(show_spinner=False)
def load_metrics() -> pd.DataFrame:
    """Load saved regression model performance metrics."""
    return pd.read_csv(METRICS_PATH)


# --- Classification Caching ---

@st.cache_resource(show_spinner=False)
def load_classification_assets() -> tuple[dict[str, Any], Any]:
    """Load classification models and scaler."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models = joblib.load(MODEL_CLASSIFICATION_PATH)
        scaler = joblib.load(PREPROCESSOR_CLASSIFICATION_PATH)
        return models, scaler


@st.cache_data(show_spinner=False)
def load_classification_metrics() -> pd.DataFrame:
    """Load saved classification model performance metrics."""
    return pd.read_csv(METRICS_CLASSIFICATION_PATH)


# --- Clustering Caching ---

@st.cache_resource(show_spinner=False)
def load_clustering_assets() -> tuple[dict[str, Any], Any]:
    """Load clustering models (KMeans, PCA, DBSCAN) and scaler."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assets = joblib.load(MODEL_CLUSTERING_PATH)
        scaler = joblib.load(PREPROCESSOR_CLUSTERING_PATH)
        return assets, scaler


@st.cache_data(show_spinner=False)
def load_clustering_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load saved clustering (KMeans & DBSCAN) metrics."""
    km = pd.read_csv(METRICS_KMEANS_PATH)
    db = pd.read_csv(METRICS_DBSCAN_PATH)
    return km, db


@st.cache_data(show_spinner=False)
def train_all_models() -> tuple[dict[str, Any], pd.DataFrame, pd.Series, pd.Series]:
    """Retrain all three models so we can compare predictions side-by-side."""
    df = load_processed_data()
    feature_cols = [c for c in df.columns if c != "charges"]
    X = df[feature_cols]
    y = df["charges"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models_cfg: dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=6,
            random_state=RANDOM_STATE, verbosity=0,
        ),
    }

    trained: dict[str, Any] = {}
    for name, model in models_cfg.items():
        model.fit(X_train, y_train)
        trained[name] = model

    return trained, X_test, y_test, y_train


# ------------------------------------------------------------------
# Prediction helper
# ------------------------------------------------------------------
def predict_from_raw(
    preprocessor: ColumnTransformer,
    model: Any,
    age: float,
    bmi: float,
    children: int,
    sex: str,
    smoker: str,
    region: str,
) -> float:
    """Transform raw inputs through the preprocessor and predict charges."""
    input_df = pd.DataFrame([{
        "age": age,
        "bmi": bmi,
        "children": children,
        "sex": sex,
        "smoker": smoker,
        "region": region,
    }])
    X_transformed = preprocessor.transform(input_df)
    prediction: float = float(model.predict(X_transformed)[0])
    return prediction


def predict_all_models(
    preprocessor: ColumnTransformer,
    models: dict[str, Any],
    age: float,
    bmi: float,
    children: int,
    sex: str,
    smoker: str,
    region: str,
) -> dict[str, float]:
    """Get predictions from every model for comparison."""
    results: dict[str, float] = {}
    for name, model in models.items():
        results[name] = predict_from_raw(
            preprocessor, model, age, bmi, children, sex, smoker, region
        )
    return results


# ------------------------------------------------------------------
# UI Components
# ------------------------------------------------------------------
def render_hero(mode: str = "Regression") -> None:
    titles = {
        "Regression": ("Insurance Cost Predictor", "Predict medical insurance charges using trained ML models &mdash; enter patient details and compare predictions."),
        "Classification": ("Smoker Status Classifier", "Predict whether a patient is a smoker based on Age, BMI, and Insurance Charges."),
        "Clustering": ("Patient Segmentation (Clustering)", "Discover natural groupings of patients based on their profile data using KMeans and DBSCAN.")
    }
    title, desc = titles.get(mode, titles["Regression"])
    st.markdown(f"""
    <div class="hero-banner">
        <h1>{title}</h1>
        <p>{desc}</p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar_navigation() -> str:
    """Navigation selector in the sidebar."""
    with st.sidebar:
        st.markdown("### Navigation")
        # Professional glassmorphism-style container for mode selection
        mode = st.radio(
            "Select Analysis Mode",
            ["Regression", "Classification", "Clustering"],
            index=0,
            help="Switch between predicting costs, classifying smoker status, or exploring patient segments."
        )
        st.markdown("---")
        return mode


def render_sidebar_inputs(mode: str = "Regression") -> dict[str, Any]:
    """Render the sidebar form and return the input values."""
    with st.sidebar:
        st.markdown(f"### {mode} Inputs")
        
        if mode == "Regression":
            age = st.slider("Age", min_value=18, max_value=64, value=33, step=1)
            bmi = st.slider("BMI", min_value=15.0, max_value=54.0, value=28.5, step=0.1, format="%.1f")
            children = st.selectbox("Number of Children", options=list(range(0, 6)), index=1)
            sex = st.radio("Sex", options=["male", "female"], horizontal=True)
            smoker = st.radio("Smoker", options=["yes", "no"], index=1, horizontal=True)
            region = st.selectbox(
                "Region",
                options=["southwest", "southeast", "northwest", "northeast"],
            )
            return {
                "age": float(age),
                "bmi": float(bmi),
                "children": int(children),
                "sex": sex,
                "smoker": smoker,
                "region": region,
            }
        else:
            # Classification or Clustering inputs: Age, BMI, Charges
            key_suffix = mode.lower()
            age = st.slider("Age", min_value=18, max_value=64, value=33, step=1, key=f"age_{key_suffix}")
            bmi = st.slider("BMI", min_value=15.0, max_value=54.0, value=28.5, step=0.1, format="%.1f", key=f"bmi_{key_suffix}")
            charges = st.number_input("Insurance Charges ($)", min_value=0.0, max_value=100000.0, value=13000.0, step=500.0, key=f"charges_{key_suffix}")
            
            res = {
                "age": float(age),
                "bmi": float(bmi),
            }
            
            if mode == "Clustering":
                smoker = st.radio("Smoker", options=["yes", "no"], index=1, horizontal=True, key=f"smoker_{key_suffix}")
                res["smoker"] = smoker
            else:
                # Classification still needs charges
                charges = st.number_input("Insurance Charges ($)", min_value=0.0, max_value=100000.0, value=13000.0, step=500.0, key=f"charges_{key_suffix}")
                res["charges"] = float(charges)
            
            return res


# ------------------------------------------------------------------
# Tab 1 — Predict
# ------------------------------------------------------------------
def tab_predict(
    preprocessor: ColumnTransformer,
    best_model: Any,
    all_models: dict[str, Any],
    inputs: dict[str, Any],
) -> None:
    """Interactive prediction tab."""

    # Best-model prediction
    best_pred = predict_from_raw(preprocessor, best_model, **inputs)

    st.markdown(f"""
    <div class="prediction-box">
        <div class="prediction-label">Predicted Annual Insurance Cost</div>
        <div class="prediction-amount">${best_pred:,.2f}</div>
        <p style="color:#64748b;font-size:.82rem;margin-top:.6rem;">
            Best model: <strong style="color:#8b5cf6;">Random Forest</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Summary cards
    cols = st.columns(6)
    labels = ["Age", "BMI", "Children", "Sex", "Smoker", "Region"]
    values = [
        str(int(inputs["age"])),
        f"{inputs['bmi']:.1f}",
        str(inputs["children"]),
        inputs["sex"].title(),
        inputs["smoker"].title(),
        inputs["region"].title(),
    ]
    colors = ["blue", "cyan", "emerald", "violet", "rose", "amber"]
    for col, label, value, color in zip(cols, labels, values, colors):
        col.markdown(f"""
        <div class="metric-card metric-{color}">
            <div class="metric-label">{label}</div>
            <p class="metric-value">{value}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # All-model comparison
    st.markdown("#### Model Comparison")
    all_preds = predict_all_models(preprocessor, all_models, **inputs)

    comp_cols = st.columns(len(all_preds))
    palette = {"Linear Regression": "#f59e0b", "Random Forest": "#10b981", "XGBoost": "#3b82f6"}
    for col, (name, pred) in zip(comp_cols, all_preds.items()):
        delta = pred - best_pred
        delta_str = f"{'+'if delta>0 else ''}{delta:,.0f} vs best" if abs(delta) > 0.5 else "Best model"
        col.metric(label=name, value=f"${pred:,.2f}", delta=delta_str)

    # Bar chart
    fig = go.Figure()
    for name, pred in all_preds.items():
        fig.add_trace(go.Bar(
            x=[name], y=[pred],
            marker_color=palette.get(name, "#6366f1"),
            text=[f"${pred:,.0f}"], textposition="outside",
            name=name,
        ))
    fig.update_layout(
        title="Prediction by Model",
        yaxis_title="Predicted Charges ($)",
        showlegend=False,
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=380,
        margin=dict(t=50, b=40),
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------
# Tab 2 — Model Performance
# ------------------------------------------------------------------
def tab_performance(all_models: dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Model comparison dashboard."""

    metrics_df = load_metrics()

    st.markdown("#### Evaluation Metrics (Test Set)")
    st.dataframe(
        metrics_df.style.format({"R2": "{:.4f}", "RMSE": "{:.2f}", "MAE": "{:.2f}"}),
        use_container_width=True,
        hide_index=True,
    )

    # Radar / grouped bar for metrics
    fig_metrics = go.Figure()
    bar_colors = ["#f59e0b", "#10b981", "#3b82f6"]
    for i, (_, row) in enumerate(metrics_df.iterrows()):
        fig_metrics.add_trace(go.Bar(
            x=["R2 Score", "RMSE", "MAE"],
            y=[row["R2"], row["RMSE"], row["MAE"]],
            name=row["Model"],
            marker_color=bar_colors[i % len(bar_colors)],
        ))
    fig_metrics.update_layout(
        barmode="group",
        title="Metric Comparison Across Models",
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=400,
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_metrics, use_container_width=True)

    # Actual vs predicted for each model
    st.markdown("#### Actual vs. Predicted")
    model_names = list(all_models.keys())
    selected = st.selectbox("Select model", model_names, index=1)
    model = all_models[selected]
    y_pred = model.predict(X_test)

    fig_avp = go.Figure()
    fig_avp.add_trace(go.Scatter(
        x=y_test, y=y_pred, mode="markers",
        marker=dict(color="#3b82f6", opacity=0.55, size=6, line=dict(width=0.4, color="#1e293b")),
        name="Predictions",
    ))
    lo, hi = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    fig_avp.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines",
        line=dict(color="#f43f5e", dash="dash", width=2),
        name="Perfect prediction",
    ))
    fig_avp.update_layout(
        title=f"Actual vs. Predicted — {selected}",
        xaxis_title="Actual Charges ($)",
        yaxis_title="Predicted Charges ($)",
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=500,
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_avp, use_container_width=True)

    # Residuals distribution
    residuals = y_test - y_pred
    fig_res = px.histogram(
        residuals, nbins=40,
        title=f"Residual Distribution — {selected}",
        labels={"value": "Residual ($)", "count": "Frequency"},
        template="plotly_dark",
        color_discrete_sequence=["#8b5cf6"],
    )
    fig_res.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=380,
        font=dict(family="Inter"),
        showlegend=False,
    )
    st.plotly_chart(fig_res, use_container_width=True)

    # Feature importance
    if hasattr(model, "feature_importances_"):
        st.markdown(f"#### Feature Importance — {selected}")
        feat_names = [c for c in load_processed_data().columns if c != "charges"]
        imp_df = (
            pd.DataFrame({"Feature": feat_names, "Importance": model.feature_importances_})
            .sort_values("Importance", ascending=True)
        )
        fig_fi = px.bar(
            imp_df, x="Importance", y="Feature", orientation="h",
            color="Importance", color_continuous_scale="Viridis",
            template="plotly_dark",
        )
        fig_fi.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            height=420,
            font=dict(family="Inter"),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_fi, use_container_width=True)


# ------------------------------------------------------------------
# Tab 3 — Data Explorer
# ------------------------------------------------------------------
def tab_explorer() -> None:
    """Interactive exploration of raw data."""

    df_raw = load_raw_data()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df_raw):,}")
    col2.metric("Avg Charges", f"${df_raw['charges'].mean():,.0f}")
    col3.metric("Avg Age", f"{df_raw['age'].mean():.1f}")
    col4.metric("Avg BMI", f"{df_raw['bmi'].mean():.1f}")

    st.markdown("#### Distribution Explorer")
    exp_col = st.selectbox(
        "Select column",
        ["charges", "age", "bmi", "children"],
    )
    hue = st.selectbox("Color by", [None, "smoker", "sex", "region"])

    if hue:
        fig_dist = px.histogram(
            df_raw, x=exp_col, color=hue, marginal="box",
            template="plotly_dark", nbins=40,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
    else:
        fig_dist = px.histogram(
            df_raw, x=exp_col, marginal="box",
            template="plotly_dark", nbins=40,
            color_discrete_sequence=["#3b82f6"],
        )
    fig_dist.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=420,
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # Scatter
    st.markdown("#### Scatter Plot")
    sc1, sc2 = st.columns(2)
    x_ax = sc1.selectbox("X axis", ["age", "bmi", "children", "charges"], index=0)
    y_ax = sc2.selectbox("Y axis", ["charges", "age", "bmi", "children"], index=0)
    scatter_hue = st.selectbox("Color by ", [None, "smoker", "sex", "region"], key="scatter_hue")

    fig_sc = px.scatter(
        df_raw, x=x_ax, y=y_ax, color=scatter_hue,
        template="plotly_dark", opacity=0.6,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_sc.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=480,
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_sc, use_container_width=True)

    # Raw data table
    with st.expander("View Raw Data Table"):
        st.dataframe(df_raw, use_container_width=True, height=400)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
# ------------------------------------------------------------------
# Classification Specific UI
# ------------------------------------------------------------------
def tab_predict_classification(models, scaler, inputs):
    """Prediction tab for classification mode."""
    
    # Preprocess inputs
    input_df = pd.DataFrame([inputs])
    X_scaled = scaler.transform(input_df)
    
    # Best model (usually SVM based on my training run)
    best_model_name = "SVM"
    model = models[best_model_name]
    pred_idx = int(model.predict(X_scaled)[0])
    prob = model.predict_proba(X_scaled)[0][pred_idx] * 100
    
    label = "Smoker" if pred_idx == 1 else "Non-Smoker"
    color = "rose" if pred_idx == 1 else "emerald"
    
    st.markdown(f"""
    <div class="prediction-box">
        <div class="prediction-label">Predicted Smoker Status <span style="background:rgba(139,92,246,0.2); color:#8b5cf6; padding:2px 8px; border-radius:10px; font-size:0.7rem; margin-left:8px; border:1px solid rgba(139,92,246,0.3);">Tuned</span></div>
        <div class="prediction-amount" style="background: linear-gradient(135deg, { '#f43f5e, #f59e0b' if pred_idx == 1 else '#10b981, #06b6d4' }); -webkit-background-clip: text;">
            {label}
        </div>
        <p style="color:#64748b;font-size:.82rem;margin-top:.6rem;">
            Confidence: <strong style="color:var(--accent-{color});">{prob:.1f}%</strong> | 
            Best model: <strong style="color:#8b5cf6;">{best_model_name}</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Metric cards for inputs
    cols = st.columns(3)
    labels = ["Age", "BMI", "Charges"]
    values = [str(int(inputs['age'])), f"{inputs['bmi']:.1f}", f"${inputs['charges']:,.0f}"]
    colors = ["blue", "cyan", "violet"]
    
    for col, l, v, c in zip(cols, labels, values, colors):
        col.markdown(f"""
        <div class="metric-card metric-{c}">
            <div class="metric-label">{l}</div>
            <p class="metric-value">{v}</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Comparison
    st.markdown("#### Model Comparison (Probability of being Smoker)")
    comp_cols = st.columns(3)
    for col, (name, m) in zip(comp_cols, models.items()):
        p_val = m.predict_proba(X_scaled)[0][1] * 100
        is_smoker = m.predict(X_scaled)[0] == 1
        col.metric(label=name, value=f"{p_val:.1f}%", delta="Smoker" if is_smoker else "Non-Smoker", 
                   delta_color="inverse" if is_smoker else "normal")


def tab_performance_classification(models):
    """Classification performance tab."""
    metrics_df = load_classification_metrics()
    st.markdown("#### Evaluation Metrics (Test Set)")
    st.dataframe(metrics_df.style.format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1-Score"]}), 
                 use_container_width=True, hide_index=True)
    
    # Best Params Expander
    with st.expander("🔍 View Optimized Hyperparameters"):
        cols = st.columns(3)
        for col, (name, model) in zip(cols, models.items()):
            col.markdown(f"**{name}**")
            # Get key params (RandomizedSearch results)
            params = model.get_params()
            if name == "Decision Tree":
                keys = ["max_depth", "min_samples_split", "criterion"]
            elif name == "KNN":
                keys = ["n_neighbors", "weights", "p"]
            else: # SVM
                keys = ["C", "kernel", "gamma"]
            
            for k in keys:
                col.code(f"{k}: {params.get(k)}")

    # Metrics Chart
    fig = go.Figure()
    palette = ["#10b981", "#3b82f6", "#8b5cf6"]
    for i, (_, row) in enumerate(metrics_df.iterrows()):
        fig.add_trace(go.Bar(
            x=["Accuracy", "Precision", "Recall", "F1-Score"],
            y=[row["Accuracy"], row["Precision"], row["Recall"], row["F1-Score"]],
            name=row["Model"],
            marker_color=palette[i % len(palette)]
        ))
    fig.update_layout(barmode="group", title="Classification Metrics Comparison", template="plotly_dark",
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Confusion Matrices
    st.markdown("#### Confusion Matrices")
    c1, c2, c3 = st.columns(3)
    c1.image(str(REPORT_DIR / "classification" / "cm_decision_tree.png"), caption="Decision Tree")
    c2.image(str(REPORT_DIR / "classification" / "cm_knn.png"), caption="KNN")
    c3.image(str(REPORT_DIR / "classification" / "cm_svm.png"), caption="SVM")


# ------------------------------------------------------------------
# Clustering Specific UI
# ------------------------------------------------------------------
def tab_predict_clustering(assets, scaler, inputs):
    """Prediction tab for clustering mode."""
    km = assets["kmeans"]
    db = assets["dbscan"]
    pca = assets["pca"]
    
    # Preprocess inputs: Age, BMI, Smoker (mapped to 1/0)
    inputs_prep = {
        "age": inputs["age"],
        "bmi": inputs["bmi"],
        "smoker": 1 if inputs["smoker"] == "yes" else 0
    }
    
    input_df = pd.DataFrame([inputs_prep])
    X_scaled = scaler.transform(input_df)
    
    # Cluster assignment
    cluster_id = km.predict(X_scaled)[0]
    avg_cost = assets["cluster_charge_means"].get(cluster_id, 0)
    group_name = assets["cluster_names"].get(cluster_id, f"Group #{cluster_id}")
    
    # PCA projection of new point
    pca_point = pca.transform(X_scaled)[0]
    
    st.markdown(f"""
    <div class="prediction-box">
        <div class="prediction-label">Assigned Patient Segment</div>
        <div class="prediction-amount">{group_name}</div>
        <p style="color:#64748b;font-size:.82rem;margin-top:.6rem;">
            Profile-based grouping (Age, BMI, Smoker) | 
            Group Avg Cost: <strong style="color:#10b981;">${avg_cost:,.0f}</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Visualization: PCA Plot
    st.markdown("#### 2D Cluster Visualization (PCA Projection)")
    
    # Data cleaning: PCA/KMeans cannot handle NaNs
    raw_for_clustering = load_raw_data().copy()
    raw_for_clustering = raw_for_clustering.dropna(subset=["age", "bmi", "smoker", "charges"])
    
    # Feature for PCA: must match training features (Age, BMI, Smoker)
    X_raw = raw_for_clustering[["age", "bmi", "smoker"]].copy()
    X_raw["smoker"] = (X_raw["smoker"] == "yes").astype(int)
    
    X_raw_scaled = scaler.transform(X_raw)
    X_pca = pca.transform(X_raw_scaled)
    # Predict clusters on background data for plotting
    labels = km.predict(X_raw_scaled)
    
    fig = go.Figure()
    # Background clusters
    for i in range(assets["best_k"]):
        mask = labels == i
        fig.add_trace(go.Scatter(
            x=X_pca[mask, 0], y=X_pca[mask, 1],
            mode="markers", name=f"Cluster {i}",
            marker=dict(opacity=0.4, size=6),
            text=[f"Age: {r.age}, Charges: ${r.charges:,.0f}" for _, r in raw_for_clustering[mask].iterrows()]
        ))
        
    # Current point
    fig.add_trace(go.Scatter(
        x=[pca_point[0]], y=[pca_point[1]],
        mode="markers+text", name="YOU",
        text=["Current Patient"], textposition="top center",
        marker=dict(color="white", size=14, symbol="star", line=dict(width=2, color="red"))
    ))
    
    fig.update_layout(
        template="plotly_dark", height=500,
        xaxis_title="Principal Component 1", yaxis_title="Principal Component 2",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter")
    )
    st.plotly_chart(fig, use_container_width=True)


def tab_performance_clustering(assets):
    """Clustering performance/optimization charts."""
    metrics_km, metrics_db = load_clustering_metrics()
    
    st.markdown("#### KMeans Grid Search: Optimal K Selection")
    c1, c2 = st.columns([2, 1])
    
    # Silhouette Plot KMeans
    fig_km = px.line(metrics_km, x="K", y="Silhouette", markers=True, title="KMeans: Silhouette Score by K")
    fig_km.update_layout(template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    c1.plotly_chart(fig_km, use_container_width=True)
    
    c2.markdown(f"""
    <div class="metric-card metric-violet">
        <div class="metric-label">Best K Selected</div>
        <p class="metric-value">{assets['best_k']}</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("#### DBSCAN Grid Search: Hyperparameter Optimization Heatmap")
    
    # Heatmap eps vs min_samples
    # Pivot for heatmap
    pivot_db = metrics_db.pivot(index="eps", columns="min_samples", values="silhouette")
    
    fig_heat = px.imshow(
        pivot_db,
        labels=dict(x="Min Samples", y="Epsilon (eps)", color="Silhouette Score"),
        x=pivot_db.columns,
        y=pivot_db.index,
        color_continuous_scale="Viridis",
        title="DBSCAN: Silhouette Score Map"
    )
    fig_heat.update_layout(template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_heat, use_container_width=True)
    
    # Histogram of cluster counts
    st.markdown("#### DBSCAN: Clusters Found vs Configuration")
    metrics_db["Config"] = "eps:" + metrics_db["eps"].astype(str) + ", ms:" + metrics_db["min_samples"].astype(str)
    
    # Best params highlight
    best_db = assets["best_db_params"]
    
    fig_bar = px.bar(
        metrics_db, x="Config", y="n_clusters", 
        color="silhouette",
        title="Number of Clusters Found (Colored by Silhouette Score)",
        labels={"n_clusters": "Number of Clusters", "Config": "Parameters"}
    )
    fig_bar.update_layout(template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", bargap=0.1)
    st.plotly_chart(fig_bar, use_container_width=True)

    st.info(f"🏆 **Optimal DBSCAN Parameters:** Epsilon: **{best_db['eps']:.1f}** | Min Samples: **{best_db['min_samples']}**")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main() -> None:
    # Navigation
    mode = render_sidebar_navigation()
    render_hero(mode)

    # Assets
    if mode == "Regression":
        preprocessor = load_preprocessor()
        best_model = load_best_model()
        all_models, X_test, y_test, _ = train_all_models()
        inputs = render_sidebar_inputs("Regression")
        
        tab1, tab2, tab3 = st.tabs(["Predict", "Model Performance", "Data Explorer"])
        with tab1:
            tab_predict(preprocessor, best_model, all_models, inputs)
        with tab2:
            tab_performance(all_models, X_test, y_test)
        with tab3:
            tab_explorer()
    elif mode == "Classification":
        class_models, class_scaler = load_classification_assets()
        inputs = render_sidebar_inputs("Classification")
        
        tab1, tab2, tab3 = st.tabs(["Smoker Prediction", "Classification Performance", "Data Explorer"])
        with tab1:
            tab_predict_classification(class_models, class_scaler, inputs)
        with tab2:
            tab_performance_classification(class_models)
        with tab3:
            tab_explorer()
    else:
        # Clustering
        assets, scaler = load_clustering_assets()
        inputs = render_sidebar_inputs("Clustering")
        
        tab1, tab2, tab3 = st.tabs(["Cluster Assignment", "Optimization Analysis", "Data Explorer"])
        with tab1:
            tab_predict_clustering(assets, scaler, inputs)
        with tab2:
            tab_performance_clustering(assets)
        with tab3:
            tab_explorer()


if __name__ == "__main__":
    main()
