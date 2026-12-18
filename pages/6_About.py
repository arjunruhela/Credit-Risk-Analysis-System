import streamlit as st

def main():
    st.set_page_config(page_title="About", layout="wide")
    st.title("ℹ️ About the System")

    st.markdown("""
    ### Project Overview
    The **Credit Risk Analysis System** is an end-to-end machine learning pipeline designed to assist financial institutions in assessing the risk associated with loan applicants.

    #### How it Works:
    1. **Data Collection**: Gathers demographic, employment, and credit history.
    2. **Feature Engineering**: Calculates key financial ratios (e.g., Debt-to-Income).
    3. **ML Pipeline**: Uses an ensemble of models (Logistic Regression, Random Forest, XGBoost) to categorize risk.
    4. **Explainability**: Provides reasons for the risk category.
    5. **Persistence**: Stores results in a SQL database for auditing.

    ---
    ### ⚠️ Financial Disclaimer
    **This system is an educational/decision-support prototype and does not constitute financial, lending, or credit advice.**
    Predictions are based on a synthetic dataset and model behavior and should not be used as the sole basis for real-world lending decisions.

    #### Limitations:
    - **Synthetic Data**: The model is trained on simulated data; real-world patterns may differ.
    - **Bias**: ML models can inherit biases from training data. Human review is mandatory.
    - **Scope**: Does not include real-time credit bureau API integration.

    ---
    ### 🎓 Technical Stack
    - **Frontend**: Streamlit, Plotly
    - **Backend**: Python 3.11, SQLAlchemy (SQLite)
    - **ML**: Scikit-Learn, XGBoost, Joblib
    """)

if __name__ == "__main__":
    main()
