import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix

from src.config import *
from src.data_loader import load_data, save_data
from src.preprocessing import get_preprocessing_pipeline
from src.feature_engineering import engineer_features

def train_model():
    print("Starting training pipeline...")

    # 1. Load and Engineer Data
    df = load_data()
    if df is None:
        print("Failed to load data. Please run generate_data.py first.")
        return

    df = engineer_features(df)

    # Define feature sets
    target = 'target_risk'
    # Drop ID and target from features
    X = df.drop(columns=[target, 'applicant_id'])
    y = df[target]

    # Encode Target
    # LOW: 0, MEDIUM: 1, HIGH: 2
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    target_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"Target Mapping: {target_mapping}")

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Identify column types
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    print(f"Numerical features: {len(numerical_cols)}")
    print(f"Categorical features: {len(categorical_cols)}")

    # 2. Preprocessing Pipeline
    preprocessor = get_preprocessing_pipeline(categorical_cols, numerical_cols)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # 3. Model Training & Comparison
    models = {
        "LogisticRegression": LogisticRegression(multi_class='multinomial', max_iter=1000, class_weight='balanced'),
        "RandomForest": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    }

    best_model = None
    best_f1 = -1
    results = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_proc, y_train)
        y_pred = model.predict(X_test_proc)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        # ROC-AUC for multi-class (OvR)
        try:
            probs = model.predict_proba(X_test_proc)
            roc = roc_auc_score(y_test, probs, multi_class='ovr', average='weighted')
        except:
            roc = 0.0

        results[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": roc
        }
        print(f"{name} -> F1: {f1:.4f}, ROC-AUC: {roc:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name

    print(f"\nSelected Model: {best_model_name}")

    # 4. Save Artifacts
    # Save Preprocessor
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    # Save Models
    joblib.dump(models["LogisticRegression"], LOGISTIC_REGRESSION_PATH)
    joblib.dump(models["RandomForest"], RANDOM_FOREST_PATH)
    joblib.dump(models["XGBoost"], XGBOOST_PATH)

    # Save Metadata
    # Convert numpy types to python types for JSON serialization
    target_mapping_serializable = {k: int(v) for k, v in target_mapping.items()}

    metadata = {
        "best_model": best_model_name,
        "metrics": results,
        "target_mapping": target_mapping_serializable,
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "feature_names": preprocessor.get_feature_names_out().tolist()
    }
    with open(MODEL_METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=4)

    print("All models and metadata saved successfully.")

if __name__ == "__main__":
    train_model()
