
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Loan Approval System",
    page_icon="🏦"
)

model = joblib.load("loan_model.pkl")

st.title("🏦 Loan Approval Prediction")
st.write("Machine Learning Project")

st.warning("Educational demo only. Not for real lending decisions.")

employment_type = st.selectbox(
    "Employment Type",
    ["Salaried", "Self-employed", "Contract"]
)

employment_years = st.number_input(
    "Employment Years", min_value=0.0, value=3.0
)

monthly_income = st.number_input(
    "Monthly Income", min_value=1, value=40000
)

loan_amount = st.number_input(
    "Loan Amount", min_value=1, value=300000
)

loan_term = st.selectbox(
    "Loan Duration", [12, 24, 36, 48, 60]
)

credit_score = st.number_input(
    "Credit Score", min_value=300, max_value=900, value=700
)

existing_loans = st.number_input(
    "Existing Loans", min_value=0, value=1
)

monthly_debt = st.number_input(
    "Monthly Existing Debt", min_value=0, value=5000
)

if st.button("Predict Loan Status"):

    r = 0.12 / 12

    emi = (
        loan_amount * r * (1+r)**loan_term
        / ((1+r)**loan_term - 1)
    )

    dti = (monthly_debt + emi) / monthly_income

    data = pd.DataFrame([{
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

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    st.metric("Estimated EMI", f"₹{emi:,.2f}")

    if prediction == 1:
        st.success("Demo Prediction: Approved")
    else:
        st.error("Demo Prediction: Rejected")

    st.metric("Estimated Approval Probability",
              f"{probability*100:.2f}%")
