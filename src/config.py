import os

# 1. Project Root Directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 2. File Paths
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'creditcard.csv')
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, 'models', 'fraud_model.keras')

# 3. Model Parameters
TEST_SIZE = 0.2
RANDOM_SEED = 42
BATCH_SIZE = 2048
EPOCHS = 30
LEARNING_RATE = 0.001