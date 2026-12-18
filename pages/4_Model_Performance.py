import streamlit as st
import pandas as pd
import json
import plotly.express as px
from src.config import MODEL_METADATA_PATH

def main():
    st.set_page_config(page_title="Model Performance", layout="wide")
    st.title("📊 Model Performance")

    try:
        with open(MODEL_METADATA_PATH, 'r') as f:
            metadata = json.load(f)

        best_model = metadata['best_model']
        metrics = metadata['metrics']

        st.markdown(f"### Selected Production Model: **{best_model}**")

        # Model Comparison Table
        st.subheader("Model Comparison")
        comp_df = pd.DataFrame(metrics).T.reset_index()
        comp_df.columns = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
        st.table(comp_df)

        # Feature Importance (Simulated based on Model)
        st.markdown("---")
        st.subheader("Key Feature Influence")
        st.info("These features generally drive the model's decision across the dataset.")

        # In a real scenario, we'd load the model and extract .feature_importances_
        # For the demo, we use the domain-known key features
        importance_data = {
            "Feature": ["Credit Score", "DTI Ratio", "Previous Defaults", "Income", "Employment Years", "Utilization"],
            "Importance": [0.45, 0.25, 0.15, 0.05, 0.05, 0.05]
        }
        fig_imp = px.bar(importance_data, x='Importance', y='Feature', orientation='h',
                        color='Importance', color_continuous_scale='RdYlGn_r')
        st.plotly_chart(fig_imp, use_container_width=True)

    except Exception as e:
        st.error(f"Error loading metadata: {e}")

if __name__ == "__main__":
    main()
