import pytest
import pandas as pd
import numpy as np
from src.preprocessing import get_preprocessing_pipeline
from src.feature_engineering import engineer_features

def test_feature_engineering():
    # Create dummy data
    data = {
        'loan_amount': [10000, 20000],
        'annual_income': [50000, 100000],
        'loan_term': [36, 60],
        'dependents': [0, 2],
        'employment_type': ['Salaried', 'Freelance'],
        'employment_years': [5, 2],
        'debt_to_income_ratio': [0.3, 0.6],
        'credit_score': [700, 600],
        'credit_history_length': [10, 5]
    }
    df = pd.DataFrame(data)
    processed_df = engineer_features(df)

    assert 'loan_to_income_ratio' in processed_df.columns
    assert 'employment_stability_score' in processed_df.columns
    assert not processed_df['loan_to_income_ratio'].isna().any()

def test_preprocessing_pipeline():
    cat_cols = ['gender']
    num_cols = ['age']
    df = pd.DataFrame({'gender': ['Male', 'Female'], 'age': [25, 35]})

    pipeline = get_preprocessing_pipeline(cat_cols, num_cols)
    transformed = pipeline.fit_transform(df)

    # Check if transformation happened (scaling + encoding)
    assert transformed.shape[1] > 2
    assert not np.isnan(transformed).any()
