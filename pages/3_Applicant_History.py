import streamlit as st
import pandas as pd
from src.database.crud import get_all_predictions

def main():
    st.set_page_config(page_title="Applicant History", layout="wide")
    st.title("📋 Applicant History")
    st.markdown("Viewing all recorded credit risk predictions.")

    try:
        records = get_all_predictions()
        if not records:
            st.info("No records found in the database.")
            return

        # Convert to list of dicts
        data = []
        for r in records:
            data.append({
                "ID": r.id,
                "Applicant": r.applicant_id,
                "Risk": r.predicted_risk,
                "Score": r.risk_score,
                "Model": r.model_name,
                "Date": r.prediction_timestamp.strftime("%Y-%m-%d %H:%M")
            })

        df = pd.DataFrame(data)

        # Filters
        col1, col2 = st.columns(2)
        with col1:
            risk_filter = st.multiselect("Filter by Risk", ['LOW', 'MEDIUM', 'HIGH'], default=['LOW', 'MEDIUM', 'HIGH'])
        with col2:
            search = st.text_input("Search Applicant ID")

        # Apply filters
        filtered_df = df[df['Risk'].isin(risk_filter)]
        if search:
            filtered_df = filtered_df[filtered_df['Applicant'].str.contains(search, case=False)]

        st.dataframe(filtered_df, use_container_width=True)

    except Exception as e:
        st.error(f"Database Error: {e}")

if __name__ == "__main__":
    main()
