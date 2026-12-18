import streamlit as st
import pandas as pd
import plotly.express as px
from src.data_loader import load_data

def main():
    st.set_page_config(page_title="Data Analysis", layout="wide")
    st.title("📈 Interactive Data Analysis")

    df = load_data()
    if df is None:
        st.error("Dataset not found.")
        return

    # Overview
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", df.isna().sum().sum())

    st.write("### Sample Data")
    st.dataframe(df.head(10), use_container_width=True)

    # Interactive EDA
    st.markdown("---")
    st.subheader("Exploratory Data Analysis")

    col_sel = st.selectbox("Select Feature to Analyze", df.columns)

    if df[col_sel].dtype == 'object':
        fig = px.histogram(df, x=col_sel, color='target_risk', barmode='group')
    else:
        fig = px.histogram(df, x=col_sel, color='target_risk', marginal='box')

    st.plotly_chart(fig, use_container_width=True)

    # Correlation
    st.markdown("---")
    st.subheader("Correlation Heatmap")
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    corr = numeric_df.corr()
    fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r')
    st.plotly_chart(fig_corr, use_container_width=True)

if __name__ == "__main__":
    main()
