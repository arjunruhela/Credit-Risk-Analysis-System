import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

# Paths
DATA_RAW = os.path.join(PROJECT_ROOT, "data", "raw", "sample_credit_data.csv")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed", "processed_credit_data.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

# Database
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///credit_risk.db")

# Model Artifacts
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
LOGISTIC_REGRESSION_PATH = os.path.join(MODEL_DIR, "logistic_regression.pkl")
RANDOM_FOREST_PATH = os.path.join(MODEL_DIR, "random_forest.pkl")
XGBOOST_PATH = os.path.join(MODEL_DIR, "xgboost.pkl")
MODEL_METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")

# Categorical mappings for synthetic data
GENDERS = ['Male', 'Female', 'Other']
MARITAL_STATUSES = ['Single', 'Married', 'Divorced', 'Widowed']
EDUCATION_LEVELS = ['High School', 'Bachelor', 'Master', 'PhD']
EMPLOYMENT_TYPES = ['Salaried', 'Self-Employed', 'Freelance', 'Unemployed']
LOAN_PURPOSES = ['Home Improvement', 'Education', 'Medical', 'Business', 'Personal']
RESIDENCE_TYPES = ['Owned', 'Rented', 'Mortgaged']

# Risk categories
RISK_CATEGORIES = ['LOW', 'MEDIUM', 'HIGH']
