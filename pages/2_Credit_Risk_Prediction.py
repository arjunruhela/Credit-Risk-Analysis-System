import streamlit as st
import pandas as pd
import plotly.express as px
from src.predict import predict_credit_risk
from src.database.crud import create_applicant, create_prediction
from src.config import GENDERS, MARITAL_STATUSES, EDUCATION_LEVELS, EMPLOYMENT_TYPES, LOAN_PURPOSES, RESIDENCE_TYPES

def main():
    st.set_page_config(page_title="Credit Risk Prediction", layout="wide")
    st.title("🔍 Analyze Credit Risk")
    st.markdown("Enter applicant details below to predict their credit risk category.")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("👤 Personal Information")
            age = st.number_input("Age", 18, 100, 30)
            gender = st.selectbox("Gender", GENDERS)
            marital = st.selectbox("Marital Status", MARITAL_STATUSES)
            dependents = st.number_input("Dependents", 0, 10, 0)
            education = st.selectbox("Education", EDUCATION_LEVELS)
            residence = st.selectbox("Residence Type", RESIDENCE_TYPES)

        with col2:
            st.subheader("💼 Employment")
            emp_type = st.selectbox("Employment Type", EMPLOYMENT_TYPES)
            emp_years = st.number_input("Employment Years", 0, 50, 5)
            income = st.number_input("Annual Income ($)", 0, 1000000, 50000)

        with col3:
            st.subheader("💳 Credit & Loan")
            credit_score = st.number_input("Credit Score", 300, 900, 650)
            utilization = st.slider("Credit Utilization (0-1)", 0.0, 1.0, 0.3)
            defaults = st.number_input("Previous Defaults", 0, 10, 0)
            loan_amount = st.number_input("Loan Amount ($)", 500, 1000000, 10000)
            loan_term = st.selectbox("Loan Term (Months)", [12, 24, 36, 48, 60])
            dti = st.number_input("Debt-to-Income Ratio (0-1)", 0.0, 1.0, 0.3)

        submit = st.form_submit_button("Analyze Credit Risk")

    if submit:
        # Construct input dictionary
        applicant_data = {
            "age": age,
            "gender": gender,
            "marital_status": marital,
            "dependents": dependents,
            "education": education,
            "residence_type": residence,
            "employment_type": emp_type,
            "employment_years": emp_years,
            "annual_income": income,
            "credit_score": credit_score,
            "utilization_ratio": utilization,
            "previous_defaults": defaults,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "debt_to_income_ratio": dti,
            # Set others to reasonable defaults if not in form
            "credit_history_length": 5,
            "num_credit_accounts": 5,
            "open_accounts": 3,
            "previous_loans": 2,
            "repayment_history": 0.8,
            "loan_purpose": "Personal",
            "existing_loan_amount": 0,
            "savings_balance": 5000,
            "collateral_value": 0
        }

        try:
            result = predict_credit_risk(applicant_data)
            risk = result['risk_category']
            score = result['risk_score']

            # UI Color
            color = "#ef4444" if risk == 'HIGH' else "#f59e0b" if risk == 'MEDIUM' else "#10b981"

            st.markdown(f"<h1 style='text-align: center; color: {color};'>{risk} RISK</h1>", unsafe_allow_html=True)
            st.markdown(f"<h3 style='text-align: center;'>Risk Score: {score} / 100</h3>", unsafe_allow_html=True)

            # Probabilities
            st.subheader("Probability Distribution")
            probs_df = pd.DataFrame(list(result['probabilities'].items()), columns=['Category', 'Probability'])
            st.plotly_chart(px.bar(probs_df, x='Category', y='Probability', color='Category',
                                 color_discrete_map={'LOW':'#10b981', 'MEDIUM':'#f59e0b', 'HIGH':'#ef4444'}),
                             use_container_width=True)

            # Explanations
            st.subheader("Key Contributing Factors")
            for exp in result['explanations']:
                st.write(f"- {exp}")

            # Save to DB
            if st.button("Save Application to History"):
                # Create applicant
                app_id = f"APP_{np.random.randint(1000, 9999)}"
                create_applicant({
                    "applicant_id": app_id,
                    "age": age,
                    "gender": gender,
                    "annual_income": income,
                    "employment_type": emp_type,
                    "credit_score": credit_score,
                    "loan_amount": loan_amount
                })
                # Create prediction
                create_prediction({
                    "applicant_id": app_id,
                    "model_name": result['model_name'],
                    "predicted_risk": risk,
                    "low_probability": result['probabilities'].get('LOW', 0),
                    "medium_probability": result['probabilities'].get('MEDIUM', 0),
                    "high_probability": result['probabilities'].get('HIGH', 0),
                    "risk_score": score
                })
                st.success(f"Application {app_id} saved successfully!")

        except Exception as e:
            st.error(f"Prediction Error: {e}")

if __name__ == "__main__":
    main()
