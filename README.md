# 🏥 Insurance Cost Predictor & Patient Analysis

An end-to-end Machine Learning project featuring an interactive Streamlit dashboard for predicting medical insurance charges, classifying smoker status, and performing patient segmentation.

---

## 🌟 Overview

This project provides a comprehensive suite of tools for insurance data analysis. It leverages several Machine Learning techniques to provide actionable insights into patient profiles and their associated costs.

### 🧩 Key Modules

1.  **💰 Insurance Cost Prediction (Regression)**
    *   Predicts annual medical charges based on patient demographics and health metrics.
    *   **Models:** Linear Regression, Random Forest, and XGBoost.
    *   **Features:** Age, BMI, Children, Sex, Smoker Status, and Region.

2.  **🚭 Smoker Status Classifier (Classification)**
    *   Classifies patients as "Smoker" or "Non-Smoker" based on their profile and insurance costs.
    *   **Models:** SVM (Optimized), Decision Tree, and KNN.
    1.  **👥 Patient Segmentation (Clustering)**
    *   Groups patients into natural clusters based on Age, BMI, and Smoker status to identify distinct health profiles.
    *   **Algorithms:** KMeans and DBSCAN with PCA-based visualization.

---

## 🚀 Getting Started

### 🛠️ Prerequisites

*   Python 3.8+
*   pip (Python package manager)

### 📥 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/insurance-cost-predictor.git
    cd insurance-cost-predictor
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 💻 Usage

Run the Streamlit dashboard locally:

```bash
streamlit run app.py
```

Once the application is running, use the sidebar to navigate between **Regression**, **Classification**, and **Clustering** modes.

---

## 📂 Project Structure

```text
.
├── app.py                  # Main Streamlit interface
├── data/                   # Raw and processed datasets
├── models/                 # Serialized model files (.joblib)
├── reports/                # Performance metrics and plots
├── src/                    # Core logic (preprocessing, training)
│   ├── preprocess.py       # Data cleaning and pipeline setup
│   ├── supervised_regression.py     # Training regression models
│   ├── supervised_classification.py # Training classification models
│   └── clustering_analysis_fixed.py # Patient segmentation logic
└── requirements.txt        # Project dependencies
```

---

## 📊 Technical Highlights

*   **Pipeline Architecture:** Uses Scikit-learn `Pipeline` and `ColumnTransformer` for robust and reproducible preprocessing.
*   **Hyperparameter Tuning:** Classification models are optimized using `RandomizedSearchCV`.
*   **Interactive Visuals:** Dynamic charts powered by Plotly for real-time model comparison and data exploration.
*   **Premium UI:** Custom CSS applied to the Streamlit dashboard for a modern, professional look and feel.

---

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 🤝 Contributing

Contributions are welcome! If you have suggestions for new features or improvements, please open an issue or submit a pull request.
