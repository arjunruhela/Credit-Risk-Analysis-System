import pandas as pd
import numpy as np
from src.config import DATA_RAW, DATA_PROCESSED

def load_data(file_path=DATA_RAW):
    """Loads the credit risk dataset from CSV."""
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def save_data(df, file_path=DATA_PROCESSED):
    """Saves the dataframe to CSV."""
    try:
        df.to_csv(file_path, index=False)
    except Exception as e:
        print(f"Error saving data: {e}")
