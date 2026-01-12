import requests
import json
import random

# 1. Define the Endpoint
url = "http://127.0.0.1:8000/predict"

# 2. Generate Dummy Data
# We need 30 features (V1-V28, Scaled_Amount, Scaled_Time)
# We set everything to 0 first (Average)
fake_features = [0.0] * 30

# Now we tweak specific "Fraud Indicators" 
# (V4, V11, V12, V14 are usually the strongest predictors in this dataset)
fake_features[3] = 10.0   # V4: High Positive 
fake_features[10] = 10.0  # V11: High Positive 
fake_features[11] = -10.0 # V12: High Negative 
fake_features[13] = -10.0 # V14: High Negative

# 3. Package the Data
payload = {
    "features": fake_features
}

# 4. Send the Request (The "Swipe")
print("Sending transaction to API...")
try:
    response = requests.post(url, json=payload)
    
    # 5. Print the Receipt
    if response.status_code == 200:
        data = response.json()
        print("\n--- TRANSACTION REPORT ---")
        print(f"Fraud Probability: {data['fraud_probability']:.4f}")
        print(f"Is Fraud?: {data['is_fraud']}")
        
        print("\nTop Contributing Factors:")
        for factor in data['top_contributing_factors']:
            print(f"  - {factor['feature']}: {factor['impact']:.4f} (Input Value: {factor['value']:.2f})")
    else:
        print("Error:", response.text)

except requests.exceptions.ConnectionError:
    print("Error: Could not connect. Is the server (uvicorn) running?")