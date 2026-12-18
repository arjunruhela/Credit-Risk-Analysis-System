import argparse
import random
import numpy as np
import pandas as pd
from src.config import *

def generate_credit_data(num_rows=5000, seed=42):
    print(f"Generating {num_rows} rows of synthetic credit risk data...")
    np.random.seed(seed)
    random.seed(seed)

    data = []
    for i in range(num_rows):
        # --- Basic Demographics ---
        applicant_id = f"APP_{1000 + i}"
        age = np.random.randint(21, 65)
        gender = random.choice(GENDERS)
        marital_status = random.choice(MARITAL_STATUSES)
        dependents = np.random.randint(0, 5)
        education = random.choice(EDUCATION_LEVELS)
        residence_type = random.choice(RESIDENCE_TYPES)

        # --- Employment ---
        employment_type = random.choice(EMPLOYMENT_TYPES)
        if employment_type == 'Unemployed':
            employment_years = 0
            annual_income = np.random.randint(0, 15000)
        else:
            employment_years = np.random.randint(1, 30)
            annual_income = np.random.randint(25000, 150000)

        # --- Credit Information ---
        # Credit score is the primary driver
        credit_score = np.random.randint(300, 850)
        credit_history_length = np.random.randint(1, 20)
        num_credit_accounts = np.random.randint(1, 15)
        open_accounts = np.random.randint(1, num_credit_accounts + 1)
        utilization_ratio = np.random.uniform(0.05, 0.95)
        previous_loans = np.random.randint(0, 10)
        previous_defaults = np.random.randint(0, 3) if credit_score < 600 else np.random.choice([0, 1], p=[0.95, 0.05])
        repayment_history = np.random.uniform(0.5, 1.0) if credit_score > 650 else np.random.uniform(0.0, 0.8)

        # --- Loan Information ---
        loan_amount = np.random.randint(5000, 50000)
        loan_term = random.choice([12, 24, 36, 48, 60])
        loan_purpose = random.choice(LOAN_PURPOSES)
        existing_loan_amount = np.random.randint(0, 30000)
        savings_balance = np.random.randint(0, 100000)
        collateral_value = np.random.randint(0, 60000)

        # Calculate debt-to-income (simplified)
        monthly_income = annual_income / 12
        monthly_debt = (existing_loan_amount / 36) + (loan_amount / loan_term)
        dti = monthly_debt / monthly_income if monthly_income > 0 else 1.0

        # --- target_risk logic (Deterministic relationship) ---
        # We calculate a "risk_score" internally to assign categories
        # Lower is better
        risk_calc = (
            (850 - credit_score) * 0.4 +
            (dti * 100) * 0.3 +
            (previous_defaults * 50) +
            (utilization_ratio * 50) -
            (employment_years * 2) -
            (repayment_history * 30)
        )

        if risk_calc < 150:
            target_risk = 'LOW'
        elif risk_calc < 300:
            target_risk = 'MEDIUM'
        else:
            target_risk = 'HIGH'

        data.append({
            'applicant_id': applicant_id,
            'age': age,
            'gender': gender,
            'marital_status': marital_status,
            'dependents': dependents,
            'education': education,
            'residence_type': residence_type,
            'employment_type': employment_type,
            'employment_years': employment_years,
            'annual_income': annual_income,
            'credit_score': credit_score,
            'credit_history_length': credit_history_length,
            'num_credit_accounts': num_credit_accounts,
            'open_accounts': open_accounts,
            'utilization_ratio': utilization_ratio,
            'previous_loans': previous_loans,
            'previous_defaults': previous_defaults,
            'repayment_history': repayment_history,
            'loan_amount': loan_amount,
            'loan_term': loan_term,
            'loan_purpose': loan_purpose,
            'existing_loan_amount': existing_loan_amount,
            'savings_balance': savings_balance,
            'collateral_value': collateral_value,
            'debt_to_income_ratio': dti,
            'target_risk': target_risk
        })

    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic credit risk data")
    parser.add_argument("--rows", type=int, default=5000, help="Number of rows to generate")
    args = parser.parse_args()

    df = generate_credit_data(num_rows=args.rows)

    # Ensure directory exists
    os.makedirs(os.path.dirname(DATA_RAW), exist_ok=True)
    df.to_csv(DATA_RAW, index=False)
    print(f"Dataset saved to {DATA_RAW}")
    print("\nRisk Distribution:\n", df['target_risk'].value_counts())
