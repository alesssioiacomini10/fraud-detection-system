import pandas as pd
import numpy as np
import tensorflow as tf
import shap
from fastapi import FastAPI
from pydantic import BaseModel
from src.config import MODEL_SAVE_PATH, DATA_PATH
from src.data_processing import load_and_clean_data

# 1. Initialize the App
# This is our web server
app = FastAPI(title="Fraud Detection API with Explanations")

# 2. Define the Input Format
# This tells the API: "Expect a list of 30 numbers" (V1-V28, Amount, Time)
class TransactionInput(BaseModel):
    features: list[float]

# 3. Load Resources (Global Variables)
# We load these once when the server starts, not for every request
print("Loading Model and Explainer...")
model = tf.keras.models.load_model(MODEL_SAVE_PATH)

# To explain the model, SHAP needs to see some "background data"
# We grab a small slice of our training data to teach SHAP what "normal" looks like
X_raw, _ = load_and_clean_data()
# We take the first 100 rows as a reference background
background_data = X_raw.iloc[:100].values
explainer = shap.GradientExplainer(model, background_data)
print("Server is Ready!")

@app.post("/predict")
def predict_fraud(transaction: TransactionInput):
    # 1. Prepare Input
    input_data = np.array(transaction.features).reshape(1, -1)
    
    # 2. Make Prediction
    prediction_prob = model.predict(input_data)[0][0]
    is_fraud = prediction_prob > 0.5
    
    # 3. Explain Why (SHAP)
    shap_values = explainer.shap_values(input_data)
    
    # Handling different SHAP versions return types
    if isinstance(shap_values, list):
        shap_vals = shap_values[0][0]
    else:
        shap_vals = shap_values[0]

    # 4. Find Top 3 Reasons
    feature_names = X_raw.columns.tolist()
    # Sort by absolute impact
    top_indices = np.argsort(np.abs(shap_vals))[-3:][::-1]
    
    top_reasons = []
    for index in top_indices:
        # --- THE FIX IS HERE ---
        # We force 'index' to be a standard Python int()
        reason = {
            "feature": feature_names[int(index)], 
            "impact": float(shap_vals[index]),
            "value": float(transaction.features[int(index)])
        }
        top_reasons.append(reason)

    # 5. Return JSON
    return {
        "fraud_probability": float(prediction_prob),
        "is_fraud": bool(is_fraud),
        "top_contributing_factors": top_reasons
    }