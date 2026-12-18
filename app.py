import streamlit as st
import plotly.express as px
import pandas as pd
import numpy as np
from src.config import *
from src.data_loader import load_data
from src.database.crud import get_all_predictions

# Custom CSS for Banking look
def apply_custom_css():
    st.markdown("""
    <style>
        .main {
            background-color: #f5f7f9;
        }
        .stMetric {
            background-color: #ffffff;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
            border-left: 5px solid #1e3a8a;
        }
        .risk-low { color: #10b981; font-weight: bold; }
        .risk-medium { color: #f59e0b; font-weight: bold; }
        .risk-high { color: #ef4444; font-weight: bold; }
        div.stButton > button:first-child {
            background-color: #1e3a8a;
            color: white;
            width: 100%;
            border-radius: 5px;
        }
    </style>
    """, unsafe_allow_html=True)

def main():
    st.set_page_config(page_title="Credit Risk Analysis System", layout="wide")
    apply_custom_css()

    st.title("🏦 Credit Risk Analysis System")
    st.markdown("### AI-powered credit risk assessment for financial decision support")

    # Load Data
    df = load_data()
    if df is None:
        st.error("Dataset not found. Please run `python generate_data.py` first.")
        return

    # --- KPI Section ---
    col1, col2, col3, col4 = st.columns(4)

    total_apps = len(df)
    low_risk = len(df[df['target_risk'] == 'LOW'])
    med_risk = len(df[df['target_risk'] == 'MEDIUM'])
    high_risk = len(df[df['target_risk'] == 'HIGH'])

    col1.metric("Total Applicants", total_apps)
    col2.metric("Low Risk", low_risk, f"{ (low_risk/total_apps)*100:.1f}%")
    col3.metric("Medium Risk", med_risk, f"{ (med_risk/total_apps)*100:.1f}%")
    col4.metric("High Risk", high_risk, f"{ (high_risk/total_apps)*100:.1f}%")

    st.markdown("---")

    # --- Analytics Section ---
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Risk Distribution")
        fig_dist = px.pie(df, names='target_risk', color='target_risk',
                          color_discrete_map={'LOW':'#10b981', 'MEDIUM':'#f59e0b', 'HIGH':'#ef4444'},
                          hole=0.4)
        st.plotly_chart(fig_dist, use_container_width=True)

    with chart_col2:
        st.subheader("Risk by Employment Type")
        fig_emp = px.histogram(df, x='employment_type', color='target_risk', barmode='group',
                               color_discrete_map={'LOW':'#10b981', 'MEDIUM':'#f59e0b', 'HIGH':'#ef4444'})
        st.plotly_chart(fig_emp, use_container_width=True)

    st.markdown("---")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Credit Score vs Risk")
        fig_score = px.box(df, x='target_risk', y='credit_score', color='target_risk',
                           color_discrete_map={'LOW':'#10b981', 'MEDIUM':'#f59e0b', 'HIGH':'#ef4444'})
        st.plotly_chart(fig_score, use_container_width=True)

    with col4:
        st.subheader("Debt-to-Income Ratio vs Risk")
        fig_dti = px.box(df, x='target_risk', y='debt_to_income_ratio', color='target_risk',
                           color_discrete_map={'LOW':'#10b981', 'MEDIUM':'#f59e0b', 'HIGH':'#ef4444'})
        st.plotly_chart(fig_dti, use_container_width=True)

if __name__ == "__main__":
    main()
