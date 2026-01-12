import numpy as np
import tensorflow as tf
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from src.data_processing import get_train_test_data
from src.config import MODEL_SAVE_PATH

def evaluate_model():
    # 1. Load Data
    _, X_test, _, y_test = get_train_test_data()
    
    # 2. Load the Trained Brain
    print(f"Loading model from {MODEL_SAVE_PATH}...")
    model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    
    # 3. Make Predictions
    print("Predicting on test data...")
    y_pred_probs = model.predict(X_test)
    
    # Convert probabilities (0.9, 0.2) to Class Labels (1, 0)
    # If prob > 0.5, it's Fraud (1)
    y_pred = (y_pred_probs > 0.5).astype(int)
    
    # 4. Generate Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # 5. Plot it nicely
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Fraud Detection Confusion Matrix')
    plt.show()

if __name__ == "__main__":
    evaluate_model()