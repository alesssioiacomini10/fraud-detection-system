import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import Precision, Recall
from src.config import LEARNING_RATE

def build_fraud_model(input_shape, output_bias=None):
    # 1. Handle the "Rare Fraud" problem
    if output_bias is not None:
        output_bias = tf.keras.initializers.Constant(output_bias)
        
    # 2. Stack the Layers
    model = Sequential([
        # Layer 1: The Entry Point
        # 16 neurons, looks at 'input_shape' features
        Dense(16, activation='relu', input_shape=(input_shape,)),
        
        # Layer 2: The Hidden Layer
        # 24 neurons to find patterns
        Dense(24, activation='relu'),
        
        # Layer 3: The "Forgetful" Layer
        # Randomly turns off 50% of neurons to prevent memorizing
        Dropout(0.5),
        
        # Layer 4: The Output
        # 1 neuron. Sigmoid squishes the answer between 0 (Safe) and 1 (Fraud)
        Dense(1, activation='sigmoid', bias_initializer=output_bias)
    ])
    
    # 3. Compile (Setup the Rules)
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=[Precision(name='precision'), Recall(name='recall')]
    )
    
    return model