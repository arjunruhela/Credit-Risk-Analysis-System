import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Calculates financial ratios and stability scores to improve model performance.
    """
    df = df.copy()

    # 1. Loan to Income Ratio: How much of their annual income is the loan amount?
    # Meaning: Higher ratio -> Higher Risk
    df['loan_to_income_ratio'] = df['loan_amount'] / (df['annual_income'] + 1)

    # 2. Monthly Payment Estimate: Rough estimate of monthly loan repayment
    # Meaning: Higher relative to income -> Higher Risk
    df['estimated_monthly_payment'] = df['loan_amount'] / (df['loan_term'] + 1)

    # 3. Income per Dependent: Financial burden per person
    # Meaning: Lower income per dependent -> Higher Risk
    df['income_per_dependent'] = df['annual_income'] / (df['dependents'] + 1)

    # 4. Employment Stability Score: Years of employment weighted by type
    # Meaning: Higher score -> Lower Risk
    employment_weights = {
        'Salaried': 1.2,
        'Self-Employed': 1.0,
        'Freelance': 0.8,
        'Unemployed': 0.0
    }
    df['employment_stability_score'] = df.apply(
        lambda row: row['employment_years'] * employment_weights.get(row['employment_type'], 0.5),
        axis=1
    )

    # 5. Loan Burden Score: Combined effect of DTI and Loan-to-Income
    # Meaning: Higher burden -> Higher Risk
    df['loan_burden_score'] = df['debt_to_income_ratio'] * df['loan_to_income_ratio']

    # 6. Credit History Strength: Correlation of length and score
    # Meaning: Higher strength -> Lower Risk
    df['credit_history_strength'] = df['credit_score'] * df['credit_history_length']

    # Handle potential Infs or NaNs resulting from divisions
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    return df
