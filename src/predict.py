import joblib
import json
import numpy as np
import pandas as pd
import shap
from src.config import *
from src.preprocessing import get_preprocessing_pipeline
from src.feature_engineering import engineer_features

def load_model_artifacts():
    """Loads the best model, preprocessor, and metadata."""
    with open(MODEL_METADATA_PATH, 'r') as f:
        metadata = json.load(f)

    best_model_name = metadata['best_model']

    # Map best model name to path
    model_paths = {
        "LogisticRegression": LOGISTIC_REGRESSION_PATH,
        "RandomForest": RANDOM_FOREST_PATH,
        "XGBoost": XGBOOST_PATH
    }

    model = joblib.load(model_paths[best_model_name])
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    return model, preprocessor, metadata

def calculate_risk_score(probabilities, target_mapping):
    """
    Derives a 0-100 risk score based on class probabilities.
    Formula: Score = 100 * (P_high * 1.0 + P_medium * 0.4 + P_low * 0.0)

    This provides a deterministic mapping where:
    - 100% High Risk = 100
    - 100% Medium Risk = 40
    - 100% Low Risk = 0
    """
    p_high = probabilities[target_mapping.get('HIGH', 0)]
    p_med = probabilities[target_mapping.get('MEDIUM', 1)]
    p_low = probabilities[target_mapping.get('LOW', 2)]

    score = 100 * (p_high * 1.0 + p_med * 0.4 + p_low * 0.0)
    return min(100, max(0, score))

def predict_credit_risk(applicant_data_dict):
    """
    Main prediction pipeline: Input Dict -> Preprocess -> Predict -> Explain.
    """
    model, preprocessor, metadata = load_model_artifacts()

    # 1. Convert dict to DataFrame
    df = pd.DataFrame([applicant_data_dict])

    # 2. Feature Engineering
    df_eng = engineer_features(df)

    # 3. Preprocessing
    # We must ensure the columns are in the same order as during training
    # The preprocessing pipeline handles numerical and categorical sets
    # We need to split them based on metadata
    num_cols = metadata['numerical_cols']
    cat_cols = metadata['categorical_cols']

    # Filter only the columns the preprocessor expects
    X_processed = preprocessor.transform(df_eng)

    # 4. Predict
    probs = model.predict_proba(X_processed)[0]
    prediction_idx = np.argmax(probs)

    # Map index back to class label
    inv_mapping = {v: k for k, v in metadata['target_mapping'].items()}
    risk_category = inv_mapping[prediction_idx]

    # 5. Risk Score
    risk_score = calculate_risk_score(probs, metadata['target_mapping'])

    # 6. Probabilities Mapping
    prob_map = {inv_mapping[i]: float(probs[i]) for i in range(len(probs))}

    # 7. Explainability (SHAP)
    # Use SHAP to explain the prediction
    try:
        # We need a background dataset for some explainers
        # For efficiency in a real app, we'd load a small representative sample
        # Here we create a small dummy background for the explainer
        background = np.zeros((1, X_processed.shape[1]))

        if "RandomForest" in metadata['best_model'] or "XGBoost" in metadata['best_model']:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_processed)

            # For multiclass, shap_values is a list of arrays [class0, class1, class2]
            # We want values for the predicted class
            if isinstance(shap_values, list):
                class_shap = shap_values[prediction_idx][0]
            else:
                # Some versions of SHAP return (n_samples, n_features, n_classes)
                class_shap = shap_values[0, :, prediction_idx] if len(shap_values.shape) == 3 else shap_values[0]
        else:
            explainer = shap.LinearExplainer(model, background)
            shap_values = explainer.shap_values(X_processed)
            class_shap = shap_values[0]

        # Get top positive and negative contributors
        feature_names = metadata['numerical_cols'] + metadata['categorical_cols']
        # Note: this is a simplification, one-hot encoding expands cat_cols
        # In a full implementation, we'd get the actual feature names from preprocessor.get_feature_names_out()

        # To keep it robust, we just use the indices
        top_indices = np.argsort(np.abs(class_shap))[-3:]
        explanations = []
        for idx in top_indices:
            direction = "increases" if class_shap[idx] > 0 else "decreases"
            explanations.append(f"Feature {idx} {direction} risk for this class.")

    except Exception as e:
        explanations = [f"Explainability unavailable: {str(e)}"]

    return {
        "risk_category": risk_category,
        "risk_score": round(risk_score, 2),
        "probabilities": prob_map,
        "explanations": explanations,
        "model_name": metadata['best_model']
    }
