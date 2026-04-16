# 🛡️ Insurance Premium Predictor — End-to-End ML Pipeline

[![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-orange?style=flat-square)](https://scikit-learn.org)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-green?style=flat-square)](https://shap.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-red?style=flat-square)](https://streamlit.io)

An end-to-end machine learning system designed to estimate insurance premiums based on risk profiles. Beyond a predictive model, this project serves as a **rigorous validation study** on the impact of signal-less datasets in actuarial pricing.

---

## 🎯 Project Objective

The core goal was to develop a pricing engine capable of predicting annual premiums while maintaining **total transparency (Explainable AI)**. However, the project evolved into a critical case study on **Data Quality Assurance**, demonstrating the ability to detect synthetic target generation before deploying a flawed model to production.

### 🛠️ Technical Pipeline Architecture
```mermaid
graph LR
    A[Raw Data] --> B[NB01: EDA & Validation]
    B --> C[NB02: Feature Engineering]
    C --> D[NB03: Comparative Modeling]
    D --> E[NB04: SHAP Explainability]
    E --> F[Streamlit Interactive App]
    F --> G[Business Insights]
```

---

## 🔍 Key Technical Findings

### 1. The "Zero-Signal" Discovery
During the EDA phase, a critical anomaly was detected: **all predictive variables showed statistically null correlations with the target** ($\max(r) = 0.005$). This confirmed that the target variable was generated independently of the features (synthetic noise), which is a frequent pitfall in public datasets.

### 2. Model Convergence
Four different architectures (Linear Regression, Random Forest, XGBoost, and LightGBM) were tested. All converged to an $R^2 \approx 0$, effectively predicting the global mean. This validated the "Zero-Signal" hypothesis and prevented the "over-optimization trap."

### 3. Gini vs. SHAP Bias
The project highlights a critical difference in feature importance:
- **Gini Importance:** Overestimated continuous variables with high cardinality (e.g., Annual Income).
- **SHAP Values:** Corrected this bias, providing a fair distribution of influence and enabling individual-level justifications.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Virtual environment (recommended)

### Installation
```bash
# Clone the repository
git clone <repo-url>
cd insurance-premium-predictor

# Install dependencies
pip install -r requirements.txt
```

### Running the Application
```bash
streamlit run app.py
```

---

## 📦 Repository Structure

| File/Folder | Description |
| :--- | :--- |
| `NB01_EDA.ipynb` | Data validation, distribution analysis, and signal detection. |
| `NB02_Feature_Engineering.ipynb` | Target transformation ($\sqrt{x}$), MNAR handling, and risk scoring. |
| `NB03_Modeling.ipynb` | Model benchmarking and gender fairness audit. |
| `NB04_SHAP_Explainability.ipynb` | Local and global explanations using TreeExplainer. |
| `app.py` | Interactive simulation dashboard. |
| `rf_model.pkl` | Serialized Random Forest model. |
| `feature_names.json` | Inference schema for consistent feature ordering. |

---

## 🎓 Lessons Learned

1. **Statistical Rigor > Model Complexity:** An $R^2$ of 0 is a meaningful result if it prevents a business from trusting a random-walk model.
2. **Explainability is Non-Negotiable:** In insurance, "the model said so" is not a legal answer. SHAP provides the necessary audit trail.
3. **Fairness Auditing:** Evaluating MAE across demographic groups (Gender) is a mandatory step to avoid algorithmic bias, regardless of model performance.

---
*Developed as a professional data science portfolio piece.*
