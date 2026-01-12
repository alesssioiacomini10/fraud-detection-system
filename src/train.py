import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from src.data_processing import get_train_test_data
from src.model_def import build_fraud_model
from src.config import BATCH_SIZE, EPOCHS, MODEL_SAVE_PATH

def main():
    # 1. Get the Data (The Prep Cook)
    # We call the function we wrote in data_processing.py
    X_train, X_test, y_train, y_test = get_train_test_data()
    print(f"Data loaded. Training on {X_train.shape[0]} samples.")

    # 2. Calculate that "Starting Bias"
    # bincount counts how many 0s and 1s are in the data
    counts = np.bincount(y_train) 
    # Formula: log( Positives / Negatives )
    initial_bias = np.log([counts[1] / counts[0]])
    print(f"Calculated initial bias: {initial_bias}")

    # 3. Build the Brain
    # We pass the number of columns (X_train.shape[1]) and the bias
    model = build_fraud_model(X_train.shape[1], output_bias=initial_bias)
    model.summary()

    # 4. Set the Referee (Early Stopping)
    # Monitor: Watch the 'val_loss' (Validation Error).
    # Patience: If error doesn't go down for 10 epochs, stop the fight.
    # Restore: Go back to the best version of the model, not the last one.
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        verbose=1, 
        patience=10, 
        mode='min', 
        restore_best_weights=True
    )

    # 5. START TRAINING
    print("Starting training...")
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE, # Read 2048 rows at a time
        epochs=EPOCHS,         # Read the whole dataset 30 times
        callbacks=[early_stopping],
        validation_data=(X_test, y_test) # Test on the hidden data after every epoch
    )

    # 6. Save the finished brain
    print(f"Saving model to {MODEL_SAVE_PATH}...")
    model.save(MODEL_SAVE_PATH)
    print("Project Run Successfully!")

if __name__ == "__main__":
    main()