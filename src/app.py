import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import shap
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")

# ── Inference Engine (Modularized Logic) ─────────────────────────────────────────
class PremiumPredictor:
    def __init__(self, model_path="models/rf_model.pkl", features_path="models/feature_names.json"):
        self.model = joblib.load(model_path)
        with open(features_path) as f:
            self.features = json.load(f)
        self.explainer = shap.TreeExplainer(self.model)
        self.base_value = float(np.array(self.explainer.expected_value).flat[0])

    def build_vector(self, age, income, health, credit, smoking, claims):
        # Age Grouping
        if age <= 30:      age_group = "18-30"
        elif age <= 45:    age_group = "31-45"
        elif age <= 60:    age_group = "46-60"
        else:              age_group = "61+"

        smoking_bin    = 1 if smoking == "Yes" else 0
        risk_score     = smoking_bin + (100 - health) / 100 + claims / 10
        high_risk_flag = int(smoking_bin == 1 and claims > 2 and health < 25)

        row = {f: 0 for f in self.features}
        row.update({
            "Age": age,
            "Annual Income": income,
            "Health Score": health,
            "Credit Score": credit,
            "Previous Claims": claims,
            "Smoking Status": smoking_bin,
            "Risk_Score": risk_score,
            "High_Risk_Flag": high_risk_flag,
            "Number of Dependents": 1,
            "Education Level": 2,
            "Vehicle Age": 5,
            "Insurance Duration": 5,
            "Customer Feedback": 2,
            "Exercise Frequency": 2,
            "Missing_Occupation_Flag": 0,
            "Missing_Claims_Flag": 0,
            "Policy_Start_Month": 6,
            "Policy_Start_Year": 2022,
            "Gender_Male": 0,
            "Marital Status_Married": 1,
            "Marital Status_Single": 0,
            "Occupation_Self-Employed": 0,
            "Occupation_Unemployed": 0,
            "Policy Type_Comprehensive": 0,
            "Policy Type_Premium": 0,
            "Location_Suburban": 0,
            "Location_Urban": 1,
            "Property Type_Condo": 0,
            "Property Type_House": 1,
        })

        # Map age groups
        group_map = {"31-45": "Age_Group_31-45", "46-60": "Age_Group_46-60", "61+": "Age_Group_61+"}
        if age_group in group_map:
            row[group_map[age_group]] = 1

        return pd.DataFrame([row])[self.features]

    def predict(self, X):
        pred_sqrt = self.model.predict(X)[0]
        return pred_sqrt ** 2, pred_sqrt

    def get_shap_impact(self, X):
        shap_vals = self.explainer.shap_values(X)[0]
        # Approximation: d(x²)/dx = 2x
        shap_dollars = shap_vals * 2 * self.base_value
        return shap_dollars

# ── Streamlit UI ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Insurance Premium Predictor",
    page_icon="🛡️",
    layout="wide",
)

st.markdown("""
<style>
.stApp { background-color: #0d1117; color: #e6edf3; }
#MainMenu, footer, header { visibility: hidden; }
.kpi-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: left;
    margin-bottom: 12px;
}
.kpi-label { font-size: 0.78rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px; }
.kpi-value { font-size: 2.2rem; font-weight: 700; line-height: 1.1; }
.kpi-value.green  { color: #3fb950; }
.kpi-value.blue   { color: #58a6ff; }
.kpi-value.orange { color: #d29922; }
.kpi-value.purple { color: #bc8cff; }
.kpi-sub { font-size: 0.82rem; color: #8b949e; margin-top: 4px; }
.section-title { font-size: 1.05rem; font-weight: 600; color: #e6edf3; letter-spacing: 0.03em; margin-bottom: 4px; }
.warning-box {
    background-color: #21262d;
    border-left: 5px solid #d29922;
    padding: 15px;
    border-radius: 4px;
    color: #c9d1d9;
    font-size: 0.9rem;
    margin-bottom: 20px;
}
.stSlider > div > div > div { background: #1f6feb !important; }
div[data-baseweb="select"] { background: #161b22 !important; }
hr { border-color: #30363d !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def init_predictor():
    return PremiumPredictor()

predictor = init_predictor()

# ── Header ────────────────────────────────────────────────────────────────────────
st.markdown("## 🛡️ Insurance Premium Predictor")
st.markdown(
    "An end-to-end ML pipeline for insurance pricing. This tool demonstrates the "
    "application of Random Forest and SHAP explainability in an actuarial context."
)

# ── Disclaimer (Crucial for Senior Portfolio) ────────────────────────────────────
st.markdown("""
<div class="warning-box">
    <strong>⚠️ Data Quality Notice:</strong> This application uses a synthetic dataset.
    Statistical analysis (R² ≈ 0) indicates that the target variable is generated randomly.
    The predictions should be treated as a <b>demonstration of the technical pipeline</strong>
    rather than actual actuarial pricing.
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Layout ────────────────────────────────────────────────────────────────────────
left, right = st.columns([1, 2], gap="large")

with left:
    st.markdown('<div class="section-title">Risk Profile Inputs</div>', unsafe_allow_html=True)
    st.markdown(" ")

    age = st.slider("Age", 18, 64, 35)
    annual_income = st.slider("Annual Income (USD)", 15_000, 200_000, 60_000, step=1_000, format="$%d")
    health_score = st.slider("Health Score", 0, 100, 70)
    credit_score = st.slider("Credit Score", 300, 850, 650)
    smoking_status = st.selectbox("Smoking Status", ["No", "Yes"])
    previous_claims = st.slider("Previous Claims", 0, 10, 0)

# ── Logic ─────────────────────────────────────────────────────────────────────────
X_input = predictor.build_vector(age, annual_income, health_score, credit_score, smoking_status, previous_claims)
pred_dollars, pred_sqrt = predictor.predict(X_input)

# Risk Score calculation for KPI
smoking_bin = 1 if smoking_status == "Yes" else 0
risk_score_val = smoking_bin + (100 - health_score) / 100 + previous_claims / 10

with right:
    # ── KPI Cards ────────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Estimated Premium</div>
            <div class="kpi-value green">${pred_dollars:,.0f}</div>
            <div class="kpi-sub">USD / Year</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Health Score</div>
            <div class="kpi-value blue">{health_score}</div>
            <div class="kpi-sub">0–100 Range</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Risk Index</div>
            <div class="kpi-value orange">{risk_score_val:.2f}</div>
            <div class="kpi-sub">Composite Score</div>
        </div>""", unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Credit Score</div>
            <div class="kpi-value purple">{credit_score}</div>
            <div class="kpi-sub">FICO Standard</div>
        </div>""", unsafe_allow_html=True)

    st.markdown(" ")

    # ── SHAP Analysis ──────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Explainable AI (XAI) — Feature Contribution</div>', unsafe_allow_html=True)
    st.markdown("How each variable influenced this specific quote (calculated via SHAP values).")
    st.markdown(" ")

    shap_dollars = predictor.get_shap_impact(X_input)

    shap_df = (
        pd.DataFrame({"feature": predictor.features, "shap": shap_dollars})
        .assign(abs_shap=lambda d: d["shap"].abs())
        .sort_values("abs_shap", ascending=True)
        .tail(12)
    )

    colors = ["#3fb950" if v >= 0 else "#f85149" for v in shap_df["shap"]]

    fig = go.Figure(go.Bar(
        x=shap_df["shap"],
        y=shap_df["feature"],
        orientation="h",
        marker_color=colors,
        text=[f"${v:+.1f}" for v in shap_df["shap"]],
        textposition="outside",
        textfont=dict(color="#e6edf3", size=11),
        hovertemplate="<b>%{y}</b><br>Impact: $%{x:.1f}<extra></extra>",
    ))

    fig.update_layout(
        paper_bgcolor="#161b22",
        plot_bgcolor="#161b22",
        font=dict(color="#e6edf3", size=12),
        xaxis=dict(
            title="Approximate Impact on Premium (USD)",
            gridcolor="#30363d",
            zerolinecolor="#58a6ff",
            zerolinewidth=1.5,
            tickfont=dict(color="#8b949e"),
        ),
        yaxis=dict(
            gridcolor="#30363d",
            tickfont=dict(color="#e6edf3", size=11),
        ),
        margin=dict(l=10, r=60, t=20, b=40),
        height=420,
        bargap=0.35,
    )

    st.plotly_chart(fig, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<span style='color:#8b949e; font-size:0.82rem;'>"
    "Python · Scikit-Learn · SHAP · Streamlit · Plotly &nbsp;|&nbsp; "
    "Pipeline: EDA $\rightarrow$ Feature Engineering $\rightarrow$ Modeling $\rightarrow$ Explainability $\rightarrow$ App"
    "</span>",
    unsafe_allow_html=True
)
