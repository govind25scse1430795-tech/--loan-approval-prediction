
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="Finova | Loan Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg,#0b1120,#111b32);
    color: #f8fafc;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: #101a2d;
    border-right: 1px solid #263650;
}

.hero {
    background: linear-gradient(120deg,#172c50,#43318a);
    padding: 32px;
    border-radius: 20px;
    border: 1px solid #46547d;
    margin-bottom: 28px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #d4def5;
    font-size: 15px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #e7edff;
    margin: 25px 0 15px 0;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #17243a;
    border: 1px solid #30415f;
    border-radius: 17px;
    padding: 15px;
}

.stTextInput input, .stNumberInput input {
    background: #1c2b43 !important;
    color: white !important;
    border-radius: 9px !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #1c2b43;
    border-radius: 9px;
}

label {
    color: #dce6fa !important;
    font-weight: 500 !important;
}

.stButton button {
    background: linear-gradient(90deg,#635bdb,#8b5cf6);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
    width: 100%;
    transition: 0.3s;
}

.stButton button:hover {
    background: linear-gradient(90deg,#5148c5,#7546e5);
    border: none;
    color: white;
}

div[data-testid="stMetric"] {
    background: #17243a;
    border: 1px solid #30415f;
    padding: 17px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #a5b4fc;
}

.footer {
    color: #8493ad;
    text-align: center;
    padding: 25px;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# TRAIN MODEL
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


# SIDEBAR
with st.sidebar:
    st.markdown("## 🏦 FINOVA")
    st.caption("LOAN INTELLIGENCE PLATFORM")
    st.divider()

    st.markdown("### Navigation")
    st.markdown("📊  Loan Dashboard")
    st.markdown("📝  Applicant Assessment")
    st.markdown("📈  Prediction Analysis")

    st.divider()

    st.markdown("### About")
    st.caption(
        "Machine learning based educational "
        "loan prediction application."
    )

    st.info("Demo version • Synthetic data")


# MAIN PAGE
st.markdown("""
<div class="hero">
    <h1>Welcome to Finova 🏦</h1>
    <p>Smart Loan Assessment & Prediction Dashboard</p>
    <p>Evaluate applicant information using a machine learning demonstration.</p>
</div>
""", unsafe_allow_html=True)


try:

    model = train_model()

    st.markdown(
        '<div class="section-title">📋 Applicant Information</div>',
        unsafe_allow_html=True
    )

    with st.form("loan_form"):

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.markdown("### 👤 Personal & Employment")

                employment_type = st.selectbox(
                    "Employment Type",
                    ["Salaried", "Self-employed", "Contract"]
                )

                employment_years = st.number_input(
                    "Employment Experience (Years)",
                    min_value=0.0,
                    max_value=50.0,
                    value=4.0
                )

                monthly_income = st.number_input(
                    "Monthly Income (₹)",
                    min_value=1,
                    value=40000
                )

                credit_score = st.number_input(
                    "Credit Score",
                    min_value=300,
                    max_value=900,
                    value=700
                )

        with col2:

            with st.container(border=True):

                st.markdown("### 💰 Loan & Financial Details")

                loan_amount = st.number_input(
                    "Loan Amount (₹)",
                    min_value=1,
                    value=300000
                )

                loan_term = st.selectbox(
                    "Loan Duration",
                    [12, 24, 36, 48, 60]
                )

                existing_loans = st.number_input(
                    "Existing Loan Count",
                    min_value=0,
                    value=1
                )

                monthly_debt = st.number_input(
                    "Monthly Existing Debt (₹)",
                    min_value=0,
                    value=5000
                )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🚀  ANALYZE LOAN APPLICATION",
            use_container_width=True
        )


    if submitted:

        r = 0.12 / 12

        emi = (
            loan_amount * r * (1+r)**loan_term
            / ((1+r)**loan_term - 1)
        )

        dti = (monthly_debt + emi) / monthly_income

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

        st.markdown("---")
        st.markdown(
            '<div class="section-title">📊 Assessment Results</div>',
            unsafe_allow_html=True
        )

        m1, m2, m3 = st.columns(3)

        m1.metric("Estimated EMI", f"₹{emi:,.0f}")
        m2.metric("Debt / Income Ratio", f"{dti:.2f}")
        m3.metric("Model Approval Probability",
                  f"{probability*100:.1f}%")

        if prediction == 1:
            st.success("✅ Demo Model Prediction: APPROVED")
        else:
            st.error("❌ Demo Model Prediction: REJECTED")

        st.caption(
            "This is a model prediction, not an actual lending decision."
        )

except Exception as e:

    st.error("Unable to load the application.")
    st.exception(e)


st.markdown("""
<div class="footer">
FINOVA LOAN INTELLIGENCE • MACHINE LEARNING PROJECT<br>
Educational demonstration using synthetic data.
Not intended for real lending decisions.
</div>
""", unsafe_allow_html=True)

