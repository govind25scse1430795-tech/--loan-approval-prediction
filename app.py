
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="Finova | Loan Predictor",
    page_icon="🏦",
    layout="wide"
)

# ---------- DESIGN ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #0b1220;
    color: #f8fafc;
    font-family: Inter, sans-serif;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}

section[data-testid="stSidebar"] {
    background: #121d30;
    border-right: 1px solid #293b55;
}

.hero {
    background: linear-gradient(120deg,#263e72,#6345a9);
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 34px;
    color: white;
    font-weight: 800;
}

.hero p {
    color: #e0e7ff;
}

.stButton button {
    background: linear-gradient(90deg,#6255dc,#9060ed);
    color: white;
    border: none;
    border-radius: 12px;
    height: 52px;
    font-weight: 700;
    font-size: 16px;
}

.stButton button:hover {
    background: #7565e8;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: #17243a;
    padding: 18px;
    border: 1px solid #30435f;
    border-radius: 15px;
}

div[data-testid="stMetricValue"] {
    color: #a5b4fc;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #152238;
    border: 1px solid #30435f;
    border-radius: 16px;
    padding: 15px;
}

label {
    color: #dce7fa !important;
}

.footer {
    text-align: center;
    color: #8797b2;
    padding: 25px;
}
</style>
""", unsafe_allow_html=True)


# ---------- MODEL ----------
@st.cache_resource
def train_model():

    df = pd.read_csv("loan_data.csv")

    features = [
        "employment_type",
        "employment_years",
        "monthly_income_inr",
        "loan_amount_inr",
        "loan_term_months",
        "credit_score",
        "existing_loan_count",
        "monthly_existing_debt_inr",
        "debt_to_income_ratio"
    ]

    X = df[features]
    y = df["loan_approved"]

    numeric = [
        "employment_years",
        "monthly_income_inr",
        "loan_amount_inr",
        "loan_term_months",
        "credit_score",
        "existing_loan_count",
        "monthly_existing_debt_inr",
        "debt_to_income_ratio"
    ]

    categorical = ["employment_type"]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X, y)

    return model


# ---------- SIDEBAR ----------
with st.sidebar:

    st.markdown("# 🏦 FINOVA")

    st.caption("SMART LOAN PREDICTION")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("📊 Dashboard")
    st.markdown("📝 Loan Application")
    st.markdown("📈 Prediction Report")

    st.divider()

    st.markdown("### Model Information")
    st.success("Model Ready")

    st.caption("Logistic Regression")
    st.caption("Training: Synthetic CSV dataset")


# ---------- HEADER ----------
st.markdown("""
<div class="hero">
    <h1>Welcome to Finova 👋</h1>
    <p>Smart Loan Approval & Financial Assessment Platform</p>
    <p>Enter applicant details below to generate a demonstration prediction.</p>
</div>
""", unsafe_allow_html=True)


try:

    model = train_model()

    # ---------- INPUTS ----------
    st.markdown("## 📝 Loan Application Form")
    st.caption("Change the values below and click Analyze Application.")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 👤 Applicant Details")

            employment_type = st.selectbox(
                "Employment Type",
                ["Salaried", "Self-employed", "Contract"]
            )

            employment_years = st.number_input(
                "Employment Experience (Years)",
                min_value=0.0,
                max_value=50.0,
                value=4.0,
                step=1.0
            )

            monthly_income = st.number_input(
                "Monthly Income (₹)",
                min_value=1,
                max_value=10000000,
                value=40000,
                step=1000
            )

            credit_score = st.number_input(
                "Credit Score",
                min_value=300,
                max_value=900,
                value=700
            )

    with col2:

        with st.container(border=True):

            st.markdown("### 💰 Loan Details")

            loan_amount = st.number_input(
                "Loan Amount (₹)",
                min_value=1,
                max_value=100000000,
                value=300000,
                step=10000
            )

            loan_term = st.selectbox(
                "Loan Duration",
                [12, 24, 36, 48, 60]
            )

            existing_loans = st.number_input(
                "Existing Loan Count",
                min_value=0,
                max_value=50,
                value=1
            )

            monthly_debt = st.number_input(
                "Monthly Existing Debt (₹)",
                min_value=0,
                value=5000,
                step=500
            )

    # ---------- EMI PREVIEW ----------
    r = 0.12 / 12

    emi = (
        loan_amount * r * (1+r)**loan_term
        / ((1+r)**loan_term - 1)
    )

    dti = (monthly_debt + emi) / monthly_income

    st.markdown("## 📊 Financial Overview")

    m1, m2, m3 = st.columns(3)

    m1.metric("Estimated EMI", f"₹{emi:,.0f}")

    m2.metric("Monthly Income", f"₹{monthly_income:,.0f}")

    m3.metric("Debt / Income Ratio", f"{dti:.2f}")

    st.caption("EMI preview assumes an illustrative 12% annual interest rate.")

    st.divider()

    # ---------- PREDICTION ----------
    if st.button("🚀 ANALYZE APPLICATION", use_container_width=True):

        input_data = pd.DataFrame([{
            "employment_type": employment_type,
            "employment_years": employment_years,
            "monthly_income_inr": monthly_income,
            "loan_amount_inr": loan_amount,
            "loan_term_months": loan_term,
            "credit_score": credit_score,
            "existing_loan_count": existing_loans,
            "monthly_existing_debt_inr": monthly_debt,
            "debt_to_income_ratio": dti
        }])

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        st.markdown("## 🎯 Prediction Result")

        if prediction == 1:

            st.success("✅ DEMO PREDICTION: LOAN APPROVED")

        else:

            st.error("❌ DEMO PREDICTION: LOAN REJECTED")

        a, b = st.columns(2)

        with a:
            st.metric(
                "Approval Probability",
                f"{probability*100:.2f}%"
            )

        with b:
            st.metric(
                "Rejection Probability",
                f"{(1-probability)*100:.2f}%"
            )

        st.progress(float(probability))

        st.markdown("### Applicant Summary")

        result = pd.DataFrame({
            "Parameter": [
                "Employment",
                "Monthly Income",
                "Loan Amount",
                "Credit Score",
                "Employment Experience",
                "Existing Loans",
                "Monthly EMI",
                "Debt to Income"
            ],
            "Value": [
                employment_type,
                f"₹{monthly_income:,}",
                f"₹{loan_amount:,}",
                credit_score,
                f"{employment_years} Years",
                existing_loans,
                f"₹{emi:,.2f}",
                f"{dti:.2f}"
            ]
        })

        st.dataframe(
            result,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "This is an educational prediction based on synthetic data, "
            "not an actual loan approval or rejection."
        )

except Exception as e:

    st.error("Application Error")
    st.exception(e)


st.markdown("""
<div class="footer">
FINOVA • LOAN INTELLIGENCE PLATFORM<br>
Educational Machine Learning Project
</div>
""", unsafe_allow_html=True)

