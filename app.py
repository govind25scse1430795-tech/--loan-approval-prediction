
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="Loan Approval System",
    page_icon="🏦",
    layout="wide"
)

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

try:
    model = train_model()

    st.title("🏦 Loan Approval Prediction System")
    st.write("Machine Learning Based Loan Assessment Demo")

    st.info("Educational project using synthetic training data. Not for actual lending decisions.")

    st.divider()

    st.subheader("Applicant Information")

    col1, col2 = st.columns(2)

    with col1:
        employment_type = st.selectbox(
            "Employment Type",
            ["Salaried", "Self-employed", "Contract"]
        )

        employment_years = st.number_input(
            "Employment Experience (Years)",
            min_value=0.0,
            value=3.0
        )

        monthly_income = st.number_input(
            "Monthly Income (₹)",
            min_value=1,
            value=40000
        )

        loan_amount = st.number_input(
            "Loan Amount (₹)",
            min_value=1,
            value=300000
        )

        loan_term = st.selectbox(
            "Loan Duration (Months)",
            [12, 24, 36, 48, 60]
        )

    with col2:
        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=700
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

    if st.button("Predict Loan Status", type="primary"):

        r = 0.12 / 12

        emi = (
            loan_amount * r * (1 + r)**loan_term
            / ((1 + r)**loan_term - 1)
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

        st.divider()
        st.subheader("Prediction Result")

        st.metric("Estimated Monthly EMI", f"₹{emi:,.2f}")

        if prediction == 1:
            st.success("Demo Prediction: Approved")
        else:
            st.error("Demo Prediction: Rejected")

        st.metric(
            "Estimated Approval Probability",
            f"{probability*100:.2f}%"
        )

except Exception as e:
    st.error("Application Error")
    st.exception(e)

